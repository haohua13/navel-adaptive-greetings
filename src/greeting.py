import navel
import asyncio
from facial_recognition import FacialRecognizer
from behavior_model import BehaviorModel
from mab_greeting_UCB import MultiArmedBandit
# from mab_greeting import MultiArmedBandit
import time
import os
import pyaudio
import webrtcvad
import numpy as np
import speech_recognition as sr
import os
import pandas as pd
from scipy.io import wavfile
import sounddevice
import ast

SAMPLE_RATE = 48000
BYTES_PER_SAMPLE = 2
FRAME_DURATION = 300  # in ms
IGNORE_PHRASES = ["hello", "how", "can", "i", "I", "help", "you", "i'm"]
credentials_json = ""
credentials_json = ""
DECIBEL_THRESHOLD = 70 # in dB

# Navel text-to-speech (Acapella software) - English 
async def navel_speaker(transcript):
    async with navel.Robot() as robot:
        robot.say("<vol,110> <lang,en1>"+transcript)

async def save_speech_data(text, rms, time):
    # create output directory if it doesn't exist
    os.makedirs('output_greeting/speech_data.txt', exist_ok = True)
    # save speech data to a file
    with open('output_greeting/speech_data.txt', 'a') as f:
        f.write(f"Speech: {text}, RMS: {rms}\n, Time: {time}")

def adjust_ambient_noise():
    r = sr.Recognizer()
    with sr.Microphone() as source:
        r.adjust_for_ambient_noise(source)
    return r

def listen_to_person(r, mab):
        """
        Listen to the person speaking
        """
        reward = 0
        transcription = False
        with sr.Microphone() as source:
            try:
                audio = r.listen(source, timeout=2, phrase_time_limit=2)
            except sr.WaitTimeoutError:
                print("Listening timed out while waiting for phrase to start.")
                reward = 0
                audio = None
                return reward
        # save audio just in case
        with open("proxemics-reward.wav", "wb") as f:
            if audio != None:
                f.write(audio.get_wav_data())
                rate, data = wavfile.read("proxemics-reward.wav")
                length = data.shape[0]/rate
                print("Audio length: ", length)
                # compute RMS
                rms = np.sqrt(np.mean(data**2))/100
                print("Aufdio RMS proxemics: ", rms)
                try:
                    transcription_pt = r.recognize_google(audio, language='pt-PT')
                    transcription_en = r.recognize_google(audio, language='en-US')
                    transcription = transcription_pt or transcription_en
                    print("Google Speech Recognition thinks you said: " + transcription + " (PT)" + transcription_en + " (EN)")
                except sr.UnknownValueError:
                    print("Google Speech Recognition could not understand audio")
                    transcription = False  
                        
                if rms > DECIBEL_THRESHOLD or transcription: # if the audio is loud enough or transcription is not empty
                    reward = 1
                else:
                    reward = 0
        return reward
        
def get_audio_device_index(p: pyaudio.PyAudio, device: str):
    for i in range(p.get_device_count()):
        dev = p.get_device_info_by_index(i)
        if device in dev["name"]:
            return i
    raise ValueError(f"Device '{device}' does not exist")

async def detect_users(robot, perception, expression_model, behavior_model, mab):          
    previous_expressions = None
    previous_user_uuid = None
    while True:
        # call the idle behavior to detect users
        found_person, detected_perception = await behavior_model.idle_behavior_static(robot, perception)
        # found_person, detected_perception = await behavior_model.idle_behavior_look_around(robot, perception)
        r = adjust_ambient_noise()
        # detection stage
        if found_person:
                    print("Person detected during idle behavior!")
                    persons = detected_perception.persons
                    if persons:
                        # always choose the closest person if there is more than one person
                        if len(persons) > 1:
                            closest_person = min(persons, key=lambda x: x.dist_mm)
                        else:
                            closest_person = persons[0]
                        current_time = time.time()
                        # save detection Data (save data when detecting users) - detection stage
                        expression = closest_person.facial_expression
                        expression_model.save_raw_expressions(expression, current_time, -1)
                        mab.save_detection_data(closest_person, current_time)
                        # only do one gaze behavior action per user detection
                        if previous_user_uuid == closest_person.uuid:
                             print("Found the same user!")
                             continue 
                        # max detection range is 2.5 meters
                        elif closest_person.dist_mm < 2500:   
                            # if it's a new/first user, check gaze, smile, proxemics and speech 
                            tolerance_frames = await behavior_model.get_frames(0, time.time()) 
                            gaze_reward, smile_reward, proxemics_reward, closest_person, current_expressions = mab.analyze_frames(tolerance_frames)
                            if (gaze_reward or smile_reward) and proxemics_reward:
                                print("User is already looking at the robot or smiling and in the right proxemics zone. Start Conversation.")
                                await behavior_model.conversation_script_infinite(robot, perception, closest_person, -1)
                            else:
                                print("User is not looking at the robot or smiling and outside of proxemics zone. Start Greeting Behavior.")
                                previous_expressions = expression
                                print("BEFORE ACTION Facial Expressions: ", previous_expressions)   
                                # choose the action based on the epsilon-greedy policy
                                # action_idx = mab.choose_action()
                                # choose the action based on the UCB sliding policy
                                action_idx = mab.choose_action_sliding_ucb()
                                print("Action index: ", action_idx)
                                action = mab.return_action_space(action_idx)
                                print("Performing action:", action)
                                initial_action_time = time.time()
                                print("Initial action time: ", initial_action_time)
                                await behavior_model.perform_action(robot, action, closest_person)
                                # action_task = asyncio.create_task(behavior_model.perform_action(robot, action, closest_person))
                                # await action_task
                                end_action_time = time.time()
                                # listen to the person speaking (2 seconds)
                                speech_reward = listen_to_person(r, mab)
                                action_time = end_action_time - initial_action_time
                                print("Time spent in performing action: ", action_time)
                                # save before greeting action user data (before greeting action)
                                episode = mab.get_episode()
                                mab.save_before_data(action, closest_person, current_time, episode+1)
                                # Windows tolerance for frames
                                # obtain frames inside the action window tolerance middle of action until end of action + 2 seconds
                                tolerance_frames = await behavior_model.get_frames(initial_action_time + action_time/2, end_action_time+2)
                                # check if theres a person in the tolerance frames
                                print("Tolerance frames: ", len(tolerance_frames))
                                # there's at least one person in the frames (at least 1 not None)
                                if any(tolerance_frames):
                                    print("Person detected in tolerance frames after greeting action!")
                                    # analyze all the frames in the tolerance window
                                    gaze_reward, smile_reward, proxemics_reward, closest_person, current_expressions = mab.analyze_frames(tolerance_frames)
                                    # update reward
                                    mab.update_reward(gaze_reward, smile_reward, proxemics_reward, speech_reward)
                                    # Greeting was successful (at least 1 positive reward)
                                    reward = gaze_reward or smile_reward or proxemics_reward or speech_reward
                                    print('Reward (gaze, smile, proxemics, speech): ', gaze_reward, smile_reward, proxemics_reward, speech_reward)
                                    ##########################################################
                                    # update the q-values based on the reward (simple epsilon-greedy)
                                    # episode = mab.update_q_values(action_idx, reward)
                                    # use update_q_values_adaptive for adaptive epsilon-greedy
                                    # episode = mab.update_q_values_adaptive(action_idx, reward)
                                    # use UCB sliding algorithm for exploration
                                    episode = mab.update_q_values_sliding_UCB_algorithm(action_idx, reward)
                                    ##########################################################
                                    ###########################################################
                                    # save action, reward and q-values of the Multi-Armed Bandit
                                    print("Action: ", action, " Reward: ", reward, " Q-values: ", mab.q_values)         
                                    # save interaction data (save data after greeting action)
                                    mab.save_interaction_data(action, closest_person, current_time, episode)
                                    # save expression data from interaction
                                    expression_model.save_raw_expressions(current_expressions, current_time, episode)
                                    print("AFTER ACTION Facial Expressions: ", current_expressions)
                                    if reward:
                                        print("Successful greeting interaction. Initializing conversation.")
                                        # conversation script
                                        await behavior_model.conversation_script_infinite(robot, perception, closest_person, episode)
                                # user not detected, thus, no reward obtained
                                else: 
                                    print("Person not detected after/during greeting action!")
                                    current_expressions = previous_expressions
                        if closest_person:
                            previous_user_uuid = closest_person.uuid
                    # reset robot state after each iteration (goes back to idle behavior)
                    await behavior_model.reset(robot)
                    await asyncio.sleep(2) # sleep for 2 seconds before next iteration


async def main(expression_model, behavior_model, mab):    
        while True:
            async with navel.Robot() as robot:
                # robot.say("<vol, 100> Starting Behavior.")
                print("Starting greeting behavior.")
                async with navel.Perception() as perception:
                    await behavior_model.reset(robot) # reset the robot state
                    # two async tasks running in parallel (detection and frame capture)
                    frame_capture_task = asyncio.create_task(behavior_model.frame_capturer(robot, perception))
                    detection_task = asyncio.create_task(detect_users(robot, perception, expression_model, behavior_model, mab))
                    _, pending = await asyncio.wait([frame_capture_task, detection_task], return_when=asyncio.FIRST_COMPLETED)
                    for task in pending:
                        task.cancel()

if __name__ == "__main__":
    
    actions = ['gaze_and_smile', 'gaze_and_wave', 'gaze_wave_approach', \
               'gaze_and_approximate', 'gaze_speak', 'gaze_approximate_speak']
    
    epsilon = 0.9 # exploration rate
    alpha = 0.1 # learning rate
    decay_rate = 0.98 # This was done so to allow high exploration in the beginning before converging into exploitation
    increase_rate = 1.01 # increase rate for epsilon
    # policy = 'epsilon_greedy'
    # policy = 'ucb'
    # policy = 'epsilon_adaptive'
    policy = 'sliding_ucb'
    current_time = time.strftime("%Y%m%d-%H%M%S")
    # create files for saving data
    os.makedirs('output_greeting/', exist_ok = True)
    mab_data = 'output_greeting/mab_data_' + policy + '.csv'
    user_data = 'output_greeting/user_data_' + policy + '.csv'
    facial_data = 'output_greeting/facial_data_' + policy + '.csv'
    before_data = 'output_greeting/before_data_' + policy + '.csv'
    previous_flag = True
    tau = 50 # sliding window size
    # If any error occurs, use the last q_value, to ensure continuous learning in different contexts
    if os.path.exists(mab_data):
        previous_results = pd.read_csv(mab_data)
        if previous_results is not None and previous_flag:
            # get last row of the previous results
            last_row = previous_results.iloc[-1]
            previous_q_value = np.array(ast.literal_eval(last_row['q_values']), dtype = float)
            previous_epsilon = float(last_row['epsilon'])
            previous_action_counts = np.array(ast.literal_eval(last_row['action_counts']), dtype = int)
            previous_episode = int(last_row['episode'])
            print("Previous Q-values: ", previous_q_value)
            print("Previous epsilon: ", previous_epsilon)
            print("Previous action counts: ", previous_action_counts)
            # obtain all 50 last row rewards for the sliding window
            last_rewards = list(previous_results['final_reward'].tail(tau))
            # obtain all 50 last row actions for the sliding window
            last_actions = list(previous_results['action_index'].tail(tau))

            print ("Last rewards: ", last_rewards)
            print ("Last actions: ", last_actions)
    else:
        previous_q_value = None
        previous_epsilon = None
        previous_action_counts = None
        previous_episode = 0
        last_rewards = None
        last_actions = None

    mab = MultiArmedBandit(actions, epsilon, alpha, decay_rate, increase_rate, \
                           policy, mab_data, user_data, before_data, \
                            previous_q_value, previous_epsilon, previous_action_counts, previous_episode, last_rewards, last_actions)
    expression_model = FacialRecognizer(facial_data)
    behavior_model = BehaviorModel(language = 'en')
    # For continuous frame capture
    asyncio.run(main(expression_model, behavior_model, mab))

        



