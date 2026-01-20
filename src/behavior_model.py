import navel
import numpy as np
import random
import asyncio
import speech_recognition as sr
from embeddings import Embeddings
from language_model_PT import LanguageModel
import time
import os
from scipy.io import wavfile
import sounddevice
from bisect import bisect_left, bisect_right
import csv
from langdetect import detect
class BehaviorModel():

    def __init__(self, language = 'pt'):

        self.language = language
        # initialize the language model and embeddings
        embeddings = Embeddings()
        os.makedirs('control-studio/scripts/haohua/memory', exist_ok=True)
        filename = 'control-studio/scripts/haohua/memory/embeddings' + time.strftime("%Y%m%d-%H%M%S") + '.csv'
        model = LanguageModel(embeddings, filename)
        self.model = model
        if self.language == 'pt':
            self.greeting_speech = "Olá! Eu sou um robô social chamado Nável."
            self.initial_scripts = [
                "Posso te ajudar em alguma coisa?", \
                "Tens tempo para falar comigo?", \
                "Gostava de falar um bocado. Podes falar?",\
                "Se tiveres tempo, gostava de falar um bocado.", \
                "Como estás? Posso ajudar-te com algo?",
                "Tens algum tempo para conversarmos?",
                "Adoraria conversar contigo.",
                "Estás a falar comigo?",
                "Se estiveres disponível, adoraria ter uma conversa.",
                "Que tal conversarmos um pouco?",
                "Estou à disposição para uma conversa."
            ]
            self.early_finish_script = ["Obrigado. Adeus!", \
                                        "Obrigado. Até à próxima!", \
                                        "Até à próxima!", \
                                        "Até à próxima! Adeus!", \
                                        "Obrigado. Até logo!", \
                                        "Até logo!",
                                        "Até à próxima! Fica bem!",
                                        "Até à próxima! Espero que tenhas um bom dia!",
                                        "Até à próxima! Obrigado pela conversa!",
                                        "Até à próxima! Espero que nos voltemos a cruzar!",
                                        "Obrigado. Até à próxima vez!",
                                        "Até à próxima! Fico feliz por termos falado!",
                                        "Obrigado pela companhia! Até breve!",
                                        "A nossa conversa foi ótima! Até logo!",
                                        "Estou feliz por ter falado contigo. Tchau!",
                                        "Foi um prazer. Até à próxima!"
                                        ]

            self.audio_repeat_script = ["Não percebi. Podes repetir, por favor?",\
                                        "Não percebi. Podes repetir?",\
                                        "Não ouvi muito bem. Podes repetir?", \
                                        "Não percebi. Estás a falar comigo?", \
                                        "Estás a falar comigo? Podes repetir por favor?",
                                        "Desculpa, não percebi. Podes repetir?",
                                        "Não consegui ouvir. Podes dizer isso novamente?",
                                        "O que disseste? Podes repetir?",
                                        "Perdão, não percebi. Podes repetir a informação?",
                                        "Não ouvi claramente. Podes repetir, por favor?",
                                        "Estava distraído. Podes repetir o que disseste?",
                                        "Não consegui captar. Podes repetir?",
                                        "Podes repetir? Não percebi muito bem."
                                        ]
            
            self.end_script = ["Até à próxima.", \
            "Gostei de falar contigo. Até à próxima.", \
            "Vemo-nos por aí! Adeus.", \
            "Tenho de ir, obrigado por me ouvir! Foi bom falar contigo. Até logo!", \
            "Agradeço a conversa. Até à próxima vez!", \
            "Espero que tenhas um ótimo dia! Até já!", \
            "Vemo-nos em breve!", \
            "Até à próxima! Fico feliz por termos falado!", \
            "Obrigado pela companhia! Até breve!", \
            "A nossa conversa foi ótima! Até logo!", \
            "Estou feliz por ter falado contigo. Tchau!", \
            "Foi um prazer. Até à próxima!"
            ]

            self.end_conversation = [". É o fim da conversa. Não me faças perguntas, termina a conversa e despede-te de uma forma amigável."]

            self.second_scripts = ["<rspd,120> <lang,pt1>O meu nome é Nável<mrk,1>. Eu sou<mrk,7> um robô.", \
                            "<rspd,120> <lang,pt1>Eu sou um robô social<mrk,1> e chamo-me Nável <mrk,7>.", \
                            "<rspd,120> <lang,pt1>Eu sou o Nável<mrk,1>. Sou um robô social<mrk,7>."]
            
            self.third_scripts = ["<rspd,120> <lang,pt1><mrk,3> Recomendo visitar Belém.<mrk,4> <mrk,3> Os pastéis de nata são deliciosos!<mrk,4>",\
                            "<rspd,120> <lang,pt1><mrk,3>Adoro a cidade <mrk,4>de Lisboa.<mrk,3>Alfama é o meu lugar favorito!<mrk,4>",\
                            "<rspd,120> <lang,pt1><mrk,3>Já foi à Gulbenkian?<mrk,4>É o meu<mrk,3> museu favorito.<mrk,4>",
                            "<rspd,120> <lang,pt1><mrk,3>Se gostar da natureza, tem que visitar Sintra<mrk,4>!",\
                            ]

        # English Version 
        else:
            self.greeting_speech = "Hello! I am the social robot Navel."

            self.initial_scripts = [
                "Can I tell you something?", \
                "Do you have time to talk to me?", \
                "Let's have a small conversation.", \
                "Are you still here? Want to chat?", \
                "Can I help you with something?",
                "Ask me anything.",
                "Ask me anything you want.",
                "How are you doing?",
                "Do you have a moment to chat?",
                "If you need help with anything, I'm here to assist you.",
                "If you have some time, I'd like to have a conversation.",
                "I’d love to talk for a bit.",
                "What’s on your mind?",
                "I'm here to assist you with any questions."
            ]
            self.early_finish_script = ["Have a nice day!",\
                                        "Thank you. See you next time!", \
                                        "See you around!", \
                                        "Thank you. Goodbye!", \
                                        "See you around! Goodbye!", \
                                        "Take care!", \
                                        "Thank you. Until next time!", \
                                        "Goodbye!", \
                                        "Wishing you all the best! See you later!", \
                                        "Take care! I hope to chat again soon!", \
                                        "I have to go too. Goodbye!", \
                                        "I have to go back to original position.", \
                                        "Until we meet again! Take care!", \
                                        "Thanks for everything! See you soon!", \
                                        "Enjoy the rest of your day! Bye!"
                                        ]
                     
            self.audio_repeat_script = ["Could you repeat that, please?", \
                                        "I didn't understand. Come closer.", \
                                        "I didn't catch that. Speak louder.", \
                                        "I didn't catch that.", \
                                        "I didn't hear you.", \
                                        "I couldn't hear you. ", \
                                        "Could you come closer to me?",\
                                        "I didn't understand. Speak louder.", \
                                        "I can't hear you well. Come closer.", \
                                        "Are you talking to me?", \
                                        "I’m having trouble hearing you. Come closer.", \
                                        "Excuse me, can you speak closer to my microphone?", \
                                        "I missed what you said. Come closer.", \
                                        "I didn’t quite understand.", \
                                        "Please speak louder.", \
                                        "I’m sorry, could you come closer to me?", \
                                        "What did you say?", \
                                        "Could you speak louder?", \
                                        "Could you speak near my microphone?"\
                                        "I'm sorry, could you speak louder?", \
                                        "I didn't catch that. Can you repeat that?",
                                        "Can you run that by me again?" \
                                            ]
            self.thinking_script = ["I am thinking. Wait.",
                                "Let me think for a moment.", 
                                "I need a moment to process.",
                                "Give me a moment to answer you.",
                                "Please wait.",
                                "Give me a second.",
                                "I will answer you in a bit.",
                                "I need a moment.",
                                "I am processing the data.",
                                "Audio is being analyzed.",
                                "Speech is being analyzed.",
                                "Generating an answer for you.",
                                "Generating a response.",
                                "Analyzing the audio.",
                                "Analyzing the speech.",
                                "Processing the data.",
                                "Please wait a moment.",
                                "Please wait for an answer.",
                                "Let me think."
                                ]
            
            self.end_script = ["Have a nice day! See you next time", \
            "I enjoyed talking to you. See you next time.", \
            "See you around! Goodbye.", \
            "I have to go, thanks for listening to me!.",
            "It was nice talking to you. Goodbye!",
            "Thank you for the conversation. See you next time!",
            "Hope you have a great day! See you later!",
            "See you soon!",
            "Until next time! Glad we talked!",
            "Thanks for the company! See you soon!",
            "Our conversation was great! Goodbye!",
            "I’m glad we talked. Bye!",
            "It was a pleasure. See you next time!"
            ]
            
            self.end_conversation = [". This is the end of the conversation. Do not ask me questions, end the conversation and bid farewell nicely."]

            self.second_scripts = ["<rspd,90> <lang,en1>My name is Navel<mrk,1>. I am<mrk,7> a robot.", \
                            "<rspd,90> <lang,en1>I am a social robot<mrk,1> and my name is Navel <mrk,7>.", \
                            "<rspd,90> <lang,en1>I am Navel<mrk,1>. I am a social robot<mrk,7>."]
            self.third_scripts = ["<rspd,90> <lang,en1><mrk,3> I recommend visiting Belém.<mrk,4> <mrk,3> The custard tarts are delicious!<mrk,4>",\
                            "<rspd,90> <lang,en1><mrk,3>I love the city <mrk,4>of Lisbon.<mrk,3>Alfama is cool!<mrk,4>",\
                            "<rspd,90> <lang,en1><mrk,3>Have you been to the Gulbenkian?<mrk,4>It's my<mrk,3> favorite museum.<mrk,4>",
                            "<rspd,90> <lang,en1><mrk,3>If you like nature, you must visit Sintra<mrk,4>!",\
                            ]
        self.thinking_script_pt = [
            "Estou a pensar. Espera.",
            "Deixa-me pensar por um momento.",
            "Preciso de um momento para processar.",
            "Dá-me um momento para te responder.",
            "Por favor, espera.",
            "Dá-me um segundo.",
            "Vou responder-te já.",
            "Preciso de um momento.",
            "Estou a processar os dados.",
            "O áudio está a ser analisado.",
            "O discurso está a ser analisado.",
            "A gerar uma resposta para ti.",
            "A gerar uma resposta.",
            "A analisar o áudio.",
            "A analisar o discurso.",
            "A processar os dados.",
            "Por favor, espera um momento.",
            "Por favor, espera por uma resposta.",
            "Deixa-me pensar.",
            "Estou a processar a informação."
            "Preciso só de um momento."]
        
        # initialize robot class
        self.acceleration = 0
        self.arm_left_angle = 0
        self.arm_right_angle = 0

        self.distance_to_move = 0.2
        self.speed = 0.2
        self.distance = 0
        self.distance_moved = 0
        self.wave_angle = 30
        self.distance_offset = 0 # Need to test this out (new update, fixed)
        self.angle_offset = 1.8 # Tested offset of angle (terrible!!!)
        self.angle_speed = 40

        self.maximum_space = 3500 # maximum distance for the robot to move
        self.personal_space_boundary = 1000 
        self.middle_social_space = 1250
        self.social_space = 1500

        # proxemics reward is 300 mm - 1000 mm
        # self.social_distance = [1000, 1500] # in mm # social and public distance
        # self.personal_distance = [300, 1000] # in mm # intimate and personal distance

        # for idle behavior
        self.positive_radius = 0.1
        self.negative_radius = -0.2

        self.positions = {
        (0, 0): [(0, self.positive_radius), (0, self.negative_radius), (self.positive_radius, 0)],
        (0, self.positive_radius): [(0, 0), (self.positive_radius, self.positive_radius)],
        (0, self.negative_radius): [(0, 0), (self.positive_radius, self.negative_radius)],
        (self.positive_radius, self.positive_radius): [(0, self.positive_radius), (self.positive_radius, 0)],
        (self.positive_radius, 0): [(0, 0), (self.positive_radius, self.positive_radius), (self.positive_radius, self.negative_radius)],
        (self.positive_radius, self.negative_radius): [(0, self.negative_radius), (self.positive_radius, 0)]
        }

        self.current_position = (0, 0)
        self.current_rotation = 0
        self.rotation_flag = False
        self.position_Flag = False

        self.frames = []
        self.frame_times = []
        self.maximum_frames = 20

    def random_head_movement(self):
        # Generate random angles for head movement
        y = random.uniform(-np.pi, np.pi)
        z = random.uniform(-np.pi, np.pi)
        rotation = navel.Bryan(0, y, z)
        # Send head overlay message to the robot
        with navel.Robot() as robot:
            robot.head_overlay(rotation)

    def head_eyelids(self, openness_l: float, openness_r: float):
        """
        Sends a message setting how open the eyes should be.

        Args: 
            openness_l: Scalar value of how open left eye should be, where 1 is open and 0 is closed.
            openness_r: Scalar value of how open right_eye should be, where 1 is open and 0 is closed.
        """
        with navel.Robot() as robot:
            robot.head_eyelids(openness_l, openness_r)
    
    def head_facial_expression(self, neutral: float, happy: float, sad: float, surprise: float, anger: float, smile: float):
        """
        Sends a message setting the facial expression of the robot. This function sets the magnitude of each of the robots five expressions.
        Each argument contains a scalar value of how extreme the argument emotion is, where emotion max is 1 and emotion minimum is 0.

        Args: 
            neutral: Sets magnitude of neutral expression.
            happy: Sets magnitude of happy expression.
            sad: Sets magnitude of sad expression.
            surprise: Sets magnitude of surprise expression.
            anger: Sets magnitude of anger expression.
            smile: Sets magnitude of smile expression.
        """

        with navel.Robot() as robot:
            robot.head_facial_expression(neutral, happy, sad, surprise, anger, smile)

    def head_mouth(self, openness: float):
        """
        Sends a message setting how wide the mouth should open.

        Args: 
            openness: Scalar value of how open the mouth should be, where 1 is open and 0 is closed.
        """

        with navel.Robot() as robot:
            robot.head_mouth(openness)
    
    def head_overlay(self, overlay: navel.Bryan):
        """
        Sends a message rotating the head from its natural position (which is determined by the direction of focus) using Tait-Bryan angles.

        Args: 
            overlay: Tait-Bryan angles describing offset from natural head position
        """

        with navel.Robot() as robot:
            robot.head_overlay(overlay)

    def look_at_cart(self, cart: navel.CartSys3d, head: float):
        """
        Sends a message to the robot to look at a specific point in space.

        Args: 
            cart: 3D Cartesian coordinates of the point to look at.
            head: Magnitude of head movement towards point, as compared to eye movement, where 0 is no head movement and 1 is full head movement.
        """

        with navel.Robot() as robot:
            robot.look_at_cart(cart, head)
    
    def look_at_person(self, uuid: str, head: float):
        """
        Sends a message to the robot to look at a specific person.

        Args: 
            uuid: Unique identifier of the person to look at.
            head: Magnitude of head movement towards person, as compared to eye movement, where 0 is no head movement and 1 is full head movement.
        """
        head = 1 # head movement is half of eye movement
        with navel.Robot() as robot:
            robot.look_at_person(uuid, head)
    
    def look_at_px(self, px: navel.Point2d, head: float):
        """
        Sends a message to the robot to look at a specific point on the screen.

        Args: 
            px: 2D pixel coordinates of the point to look at.
            head: Magnitude of head movement towards point, as compared to eye movement, where 0 is no head movement and 1 is full head movement.
        """

        with navel.Robot() as robot:
            robot.look_at_px(px, head)
        
    def next_frame(self):
        """
        Returns the next frame of perception data from the robot's camera.

        Returns: 
            Perception data of the next frame.
        """

        with navel.Robot() as robot:
            return robot.next_frame()
    
    async def rotate_arms(self, robot: navel.Robot, left_angle: float, right_angle: float):
        """
        Sends a message to the robot to rotate its arms. The arm motion is limited in the upper back and arms can not do a full rotation.
        Rotation is around robot's -Y axis. 0 is straight down, positive is up and negative is down. 

        Args: 
            left_angle: Angle of the left arm in degrees.
            right_angle: Angle of the right arm in degrees.
        """

        robot.rotate_arms(left_angle, right_angle)

    async def rotate_base(self, angle: float, speed: float | None = None, acceleration: float | None = None):
        """
        Sends a rotate command to the robot. Command rotates the robot around Z axis by desired angle. 
        If no speed/acceleration are defined, the maximum will be used.

        Args: 
            angle: Rotation magnitude and direction in degrees.
            speed: Desired peak speed of movement in m/s.
            acceleration: Desired peak acceleration of movement in m/s^2.
        """

        with navel.Robot() as robot:
            robot.rotate_base(angle, speed, acceleration)
    
    async def say(self, text: str):
        """
        Sends a message to the robot to say a specific text.

        Args: 
            text: Text to be spoken by the robot.
        """
        async with navel.Robot() as robot:
            # current_time = time.time()
            # b = detect(text)
            # print("Time taken to detect language: ", time.time() - current_time)
            robot.say("<rspd, 95><vol, 190>" + text)    
            # if b == 'pt':
            #     robot.say("<lang,pt1><rspd,95> <vol, 190>" + text)
            # elif b == 'en':
            #     robot.say("<lang,en1><rspd,85><vol, 150>" + text)
            # else:
            #     robot.say("<lang,pt1><rspd,100><vol, 190>" + text)
            # robot.say("<lang,pt1><rspd,120>" + text)

    def move_and_rotate_base(self, distance: float, angle: float, speed: float | None = None, acceleration: float | None = None):
        """
        Sends both a move and rotate command to the robot. 
        Command translates the robot forward/backward by the desired distance and rotates it around Z axis by desired angle. 
        If no speed/acceleration are defined, the maximum will be used. Rotational speed is calculated to match movement speed. 

        Args: 
            distance: Distance to move in meters.
            angle: Rotation magnitude and direction in degrees.
            speed: Desired peak speed of movement in m/s.
            acceleration: Desired peak acceleration of movement in m/s^2.
        """

        with navel.Robot() as robot:
            robot.move_and_rotate_base(distance, angle, speed, acceleration)
    
    def tilt_base(self, x_percent: float, y_percent: float):
        """
        Sends tilt body command to robot.

        Args: 
            x_percent: Tilt around X axis as a fraction of maximum. -1(left) to 1(right).
            y_percent: Tilt around Y axis as a fraction of maximum. -1(down) to 1(up).
        """

        with navel.Robot() as robot:
            robot.tilt_base(x_percent, y_percent)

    async def close_eyes(self, robot: navel.Robot):
        """
        Sends a message to the robot to close the eyes.
        """
        robot.head_eyelids(0, 0)

    async def open_eyes(self, robot: navel.Robot):
        """
        Sends a message to the robot to open the eyes.
        """
        robot.head_eyelids(1, 1)


    async def glance(self, robot: navel.Robot, person: navel.Person):
        """
        Sends a message to the robot to glance at a specific person for a duration of 1/2 seconds to the person and return gaze in front of navigation

        Args: 
            person: Person to look at.
        """
                    
        # robot.set_bookmark_callback(0, self.close_eyes(robot))
        # robot.set_bookmark_callback(1, self.open_eyes(robot))

        await robot.look_at_person(person.uuid, 0.8)
        await asyncio.sleep(1)
        # robot.say("I'm <mrk,0>glancing <mrk,1>.")
        await self.close_eyes(robot)
        await asyncio.sleep(0.5)
        await self.open_eyes(robot)

        await robot.look_at_cart(navel.CartSys3d(navel.CoordSystem(3), 0, 0, 0), 1.0)
    
    async def gaze_aversion(self, robot: navel.Robot, person: navel.Person):
        """
        Sends a message to the robot to gaze at a specific person in an aversion manner

        Args:
            person: Person to look at.
        """
        left_eye = person.landmarks.eye_left
        right_eye = person.landmarks.eye_right
        print('Eye position:', left_eye, right_eye)
        middle_position_x = int((left_eye.x + right_eye.x) /2)
        middle_position_y = int((left_eye.y + right_eye.y)/2 )
        aversion_point = navel.Point2d(middle_position_x -int(middle_position_x/4), middle_position_y-int(0.7*middle_position_y))
        await robot.look_at_px(aversion_point, 0.5)
        await asyncio.sleep(2)
    
    async def gaze_in_front(self, robot: navel.Robot):
        """
        Sends a message to the robot to gaze in front of navigation
        """
        await robot.look_at_cart(navel.CartSys3d(navel.CoordSystem(2), 0, 0, 0), 1.0)
        await asyncio.sleep(4)
        # robot.say("I am busy.")
        # robot.say("Gaze in front action.")
        await robot.look_at_cart(navel.CartSys3d(navel.CoordSystem(3), 0, 0, 0), 1.0)

    async def frown(self, robot: navel.Robot, person: navel.Person):
        """
        Sends a message to the robot to frown.
        """
        await robot.look_at_person(person.uuid, 1.0)
        await robot.head_facial_expression(0, 0, 1, 0, 0, 0)
        await asyncio.sleep(1)
        await robot.head_facial_expression(0, 0, 0, 0, 0, 0)
        await robot.look_at_cart(navel.CartSys3d(navel.CoordSystem(3),0, 0, 0), 1.0)

    async def change_facial_expressions(self, robot: navel.Robot, expressions: dict):
        """
        Sends a message to the robot to change its facial expression.

        Args:
            neutral: Sets magnitude of neutral expression.
            happy: Sets magnitude of happy expression.
            sad: Sets magnitude of sad expression.
            surprise: Sets magnitude of surprise expression.
            anger: Sets magnitude of anger expression.
            smile: Sets magnitude of smile expression.
        """
        await robot.head_facial_expression(expressions.neutral, expressions.happy, expressions.sad, expressions.surprise, expressions.anger, expressions.happy)
        
    async def change_mouth_openness(self, robot: navel.Robot, expressions: dict):
        """
        Sends a message to the robot to change the openness of its mouth.

        Args:
            openness: Scalar value of how open the mouth should be, where 1 is open and 0 is closed.
        """
        await robot.head_mouth(expressions.surprise)

    async def wave(self, robot: navel.Robot):
        """
        Sends a message to the robot to wave.
        """
        robot.rotate_arms(180, 0)
        # rotate the arm around (simulate a waving motion)
        for _ in range(2):  # repeat a few times to create a waving effect
            await robot.rotate_base(-self.wave_angle)
            await asyncio.sleep(0.1)
            await robot.rotate_base(self.wave_angle)
            await asyncio.sleep(0.1)
            await robot.rotate_base(self.wave_angle) 
            await asyncio.sleep(0.1)
            await robot.rotate_base(-self.wave_angle)   # Return to the initial position
        await robot.rotate_arms(0, 0)

    async def user_in_personal_space(self, robot: navel.Robot):
        robot.set_bookmark_callback(3, self.rotate_arms(robot, 90, 0 ))
        robot.set_bookmark_callback(4, self.rotate_arms(robot, 0, 0))
        await robot.move_base(0, 0) # stop the robot, too close to the person
        await robot.say("<mrk,3>Personal space.<mrk,4>")

    async def navigate_to(self, robot: navel.Robot, destination: navel.CartSys3d):
        """
        Sends a message to the robot to navigate to a specific destination

        Args:
            destination: 3-D destination position to navigate to.
        """
        await robot.look_at_cart(destination, 1.0)
        await robot.move_base(1.0)
        # here we define the navigation logic
    
    async def look_around_for_person(self, robot: navel.Robot):
        """
        Continuously rotates the robot until it detects a person.
        """
        while True:
            await robot.rotate_base(30)  # rotate by 30 degrees
            data = await robot.next_frame()
            if data.persons:
                return data.persons[0].uuid
            await robot.move_base(0.2)
            await asyncio.sleep(0.1)  # short pause to prevent too fast rotation
    
    async def approximate_person_distance(self, robot: navel.Robot, person: navel.Person):
        """
        Moves the robot closer to the detected person using the person's bounding box.

        Args:
            person: Person to approximate distance to. in mm
        """
        if person:
            self.distance = person.dist_mm # current distance
            print('Initial Distance: ', self.distance)
            while self.distance > self.middle_social_space and self.distance < self.maximum_space:
                await robot.move_base(self.distance_to_move, self.speed)
                self.distance = self.distance - self.distance_to_move*1000
                robot.look_at_person(person.uuid, 1.0) # maintain gaze at the person
                await asyncio.sleep(0.01)
                self.distance_moved += self.distance_to_move*1000
                print(self.distance)
            await robot.move_base(0.1, self.speed) # always move a little bit closer regardless of the distance
            self.distance = self.distance - 0.1*1000
            self.distance_moved = self.distance_moved + 0.1*1000

    async def gaze(self, robot: navel.Robot, person: navel.Person):
        """
        Sends a message to the robot to gaze at a specific person

        Args:
            person: Person to look at.
        """
        await robot.look_at_person(person.uuid, 1.0)
        await asyncio.sleep(1)
        
    async def gaze_and_smile(self, robot: navel.Robot, person: navel.Person):
        """
        Sends a message to the robot to smile.
        """
        if person:
            await robot.look_at_person(person.uuid, 1.0)
        await robot.head_facial_expression(0, 1, 0, 0, 0, 1)
        await asyncio.sleep(1)

    async def gaze_and_wave(self, robot: navel.Robot, person: navel.Person):
        """
        Sends a message to the robot to look at the user, raise an arm, and wave with its body.
        """
        robot.rotate_arms(180, 0)
        if person:
            await robot.look_at_person(person.uuid, 1.0)
        # rotate the arm around (simulate a waving motion)
        for _ in range(1):  # repeat a few times to create a waving effect
            await robot.rotate_base(-self.wave_angle)
            await asyncio.sleep(0.05)
            await robot.rotate_base(self.wave_angle)
            await asyncio.sleep(0.05)
            await robot.rotate_base(self.wave_angle) 
            await asyncio.sleep(0.05)
            await robot.rotate_base(-self.wave_angle)   # Return to the initial position
        await robot.rotate_arms(0, 0)
        await asyncio.sleep(1)
    
    async def gaze_wave_approach(self, robot: navel.Robot, person: navel.Person):
        """
        Sends a message to the robot to gaze, wave and approach slightly a person
        """
        robot.rotate_arms(180, 0)
        if person:
            await robot.look_at_person(person.uuid, 1.0)
        # rotate the arm around (simulate a waving motion)
        for _ in range(1):  # repeat a few times to create a waving effect
            await robot.rotate_base(-self.wave_angle)
            await asyncio.sleep(0.05)
            await robot.rotate_base(self.wave_angle)
            await asyncio.sleep(0.05)
            await robot.rotate_base(self.wave_angle) 
            await asyncio.sleep(0.05)
            await robot.rotate_base(-self.wave_angle)   # Return to the initial position
        if person:
            self.distance = person.dist_mm
        else:
            self.distance = self.social_space
        await asyncio.sleep(0.05)
        robot.rotate_arms(0, 0)
        await asyncio.sleep(0.05)
        print(self.distance)
        while self.distance > self.personal_space_boundary and self.distance <self.maximum_space: # inside the social distance, reaches proxemics reward (personal space)
            await robot.move_base(self.distance_to_move, self.speed)
            self.distance = self.distance - self.distance_to_move*1000
            print(self.distance)
            self.distance_moved += self.distance_to_move*1000
            await asyncio.sleep(0.1)

    async def gaze_and_approximate(self, robot: navel.Robot, person: navel.Person):
        """
        Sends a message to the robot to gaze at a person and approximate the distance to the person.

        Args:
            person: Person to look at.
        """
        if person:
            robot.look_at_person(person.uuid, 1.0)
        await self.approximate_person_distance(robot, person)
        await asyncio.sleep(1)
    
    async def gaze_speak(self, robot: navel.Robot, person: navel.Person):
        """
        Sends a message to the robot to gaze at a person and speak.

        Args:
            person: Person to look at.
        """
        if person:
            robot.look_at_person(person.uuid, 1.0)
        if self.language == 'pt':
            await robot.say("<lang,pt1><rspd,120>" + self.greeting_speech)
        elif self.language == 'en':
            await robot.say("<lang,en1><rspd,95>" + self.greeting_speech)
        await asyncio.sleep(1)
    
    async def gaze_approximate_speak(self, robot: navel.Robot, person: navel.Person):
        """
        Sends a message to the robot to gaze at a person, approximate the distance to the person and speak.

        Args:
            person: Person to look at.
        """
        if person:
            robot.look_at_person(person.uuid, 1.0)

        if self.language == 'pt':
            await robot.say("<lang,pt1><rspd,120>" + self.greeting_speech)
        elif self.language == 'en':
            await robot.say("<lang,en1><rspd,95>" + self.greeting_speech)
        await self.approximate_person_distance(robot, person)
        await asyncio.sleep(1)
    
    async def look_around(self, robot: navel.Robot, person: navel.Person):
        """
        Sends a message to the robot to look around. Rotate base and head
        """
        await robot.rotate_base(90)
        await robot.rotate_base(-180)
        await asyncio.sleep(0.5)
        await robot.rotate_base(90)
        await robot.look_at_person(person.uuid, 1)
        await asyncio.sleep(1)

    async def search(self, robot: navel.Robot, perception: navel.Perception):
        data = await perception.next_frame()
        if data.persons:
            return True, data
        return False, data
    
    async def idle_behavior_static(self, robot: navel.Robot, perception: navel.Perception):
        """
        Test the idle behavior by standing still and moving arms, rotating around.
        """
        left_angle_choices = [0, 5, 10, 15, 20, 25, 30, 35, 40, 45]
        right_angle_choices = [0, 5, 10, 15, 20, 25, 30, 35, 40, 45]
        rotation_choices = [0, 10, -10, 15, 30, -15, -30, 45, -45, 5, -5, 20, -20, 25, -25]
        # movement_choices = [0, 0.025, 0.1, 0.2]
        movement_choices = [0]
        waiting_time_choices = [0, 0.1, 0.5, 1, 1.5, 2]

        found_person, data = await self.search(robot, perception)
        while not found_person:
            left_angle = np.random.choice(left_angle_choices)
            right_angle = np.random.choice(right_angle_choices)
            rotation = np.random.choice(rotation_choices)
            movement = np.random.choice(movement_choices)
            waiting_time = np.random.choice(waiting_time_choices)
            await self.rotate_arms(robot, left_angle, right_angle)
            await robot.rotate_base(rotation*self.angle_offset)
            await robot.move_base(movement, self.speed-0.1)
            self.current_rotation = rotation
            found_person, data = await self.search(robot, perception)
            if found_person:
                break
            await asyncio.sleep(waiting_time)
            await robot.move_base(-movement, self.speed-0.1)
            await self.rotate_arms(robot, 0, 0)
            await robot.rotate_base(-rotation*self.angle_offset)
            self.current_rotation = 0
            found_person, data = await self.search(robot, perception)
            if found_person:
                break
            await asyncio.sleep(waiting_time)
        return found_person, data

    async def idle_behavior_look_around(self, robot: navel.Robot, perception: navel.Perception):
        """
        Test the idle behavior by looking around and moving arms.
        """
        distance_choices = [0.1]
        speed = 0.1
        side_distance_choices = [0.1]
        look_around_angle_choices = [30, 45]
        going_back_speed = 0.2
        found_person, data = await self.search(robot, perception)
        left_choices = [0, 5, 10, 15, 20]
        right_choices = [0, 5, 10, 15, 20]
        while not found_person:
            random = np.random.rand() # random number to choose left or right side
            look_around_angle = np.random.choice(look_around_angle_choices) # for look around angle
            distance = np.random.choice(distance_choices) # random distance to move forward
            side_distance = np.random.choice(side_distance_choices) # for side distance to move

            # 1. robot move forward 
            await robot.move_base(distance, speed)
            self.current_position = (distance, 0)
            print("First behavior: ", self.current_position)
            # check if person is found
            found_person, data = await self.search(robot, perception)
            if found_person:
                break
            # 2. robot rotates
            await robot.rotate_base(look_around_angle*self.angle_offset)
            self.current_rotation = look_around_angle
            print("Second behavior: ", self.current_rotation)
            # check if person is found
            found_person, data = await self.search(robot, perception)
            if found_person:
                break
            # 3. robot rotates to other direction º45
            await robot.rotate_base(-look_around_angle*2*self.angle_offset)
            self.current_rotation = -look_around_angle
            print("Third behavior: ", self.current_rotation)
            # check if person is found
            found_person, data = await self.search(robot, perception)
            if found_person:
                break
            # 4. rotates back to 0 and moves forward 
            await robot.rotate_base(look_around_angle*self.angle_offset)
            self.current_rotation = 0
            await robot.move_base(distance, speed)
            print("Fourth behavior: ", self.current_position, self.current_rotation)
            self.current_position = (distance, 0)
            # check if person is found
            found_person, data = await self.search(robot, perception)
            if found_person:
                break
            # 5. robot rotates 45º
            await robot.rotate_base(look_around_angle*self.angle_offset)
            self.current_rotation = look_around_angle
            print("Fifth behavior: ", self.current_rotation)
            # check if person is found
            found_person, data = await self.search(robot, perception)
            if found_person:
                break
            # 6. robot rotates to other direction º45
            await robot.rotate_base(-look_around_angle*2*self.angle_offset)
            self.current_rotation = -look_around_angle
            print("Sixth behavior: ", self.current_rotation)
            # check if person is found
            found_person, data = await self.search(robot, perception)
            if found_person:
                break
            # 8. rotates back to 0
            await robot.rotate_base(look_around_angle*self.angle_offset)
            self.current_rotation = 0
            print("Seventh behavior: ", self.current_rotation)
            # 9. robot rotates to left or right direction
            if random > 0.5:
                print('Left Side')
                await robot.rotate_base(2*45*self.angle_offset)
                self.current_rotation = 2*45
                # check if person is found
                found_person, data = await self.search(robot, perception)
                if found_person:
                    break
                # 10. robot moves forward
                await robot.move_base(side_distance, speed)
                self.current_position = (self.current_position[0], side_distance)
                # check if person is found
                found_person, data = await self.search(robot, perception)
                if found_person:
                    break
                # 11. robot rotates looking around
                await robot.rotate_base(look_around_angle*self.angle_offset)
                self.current_rotation = 90 + look_around_angle
                # check if person is found
                found_person, data = await self.search(robot, perception)
                if found_person:
                    break
                # 12. robot rotates to other direction
                await robot.rotate_base(-2*look_around_angle*self.angle_offset)
                self.current_rotation = 90-look_around_angle
                # check if person is found
                found_person, data = await self.search(robot, perception)
                if found_person:
                    break
                # 13. rotates back to 90
                await robot.rotate_base(look_around_angle*self.angle_offset)
                self.current_rotation = 90
                # check if person is found
                found_person, data = await self.search(robot, perception)
                if found_person:
                    break
                # calculate angle and distance to go back to original position
                angle_to_rotate = (-135)*self.angle_offset
                distance_to_move = np.sqrt(side_distance**2 + (2*distance)**2)
                print("Robot has returned to the original position: ", angle_to_rotate, distance_to_move)
                # 14. robot rotates and moves back to original position
                await robot.rotate_base(-angle_to_rotate)
                await robot.move_base(distance_to_move, going_back_speed)
                await robot.rotate_base(-angle_to_rotate)
                self.current_position = (0, 0)
                self.current_rotation = 0
            else:
                # alternative direction
                print('Right Side')
                await robot.rotate_base(-look_around_angle*2*self.angle_offset)
                self.current_rotation = -look_around_angle*2
                # check if person is found
                found_person, data = await self.search(robot, perception)
                if found_person:
                    break
                # robot moves forward
                await robot.move_base(side_distance, speed)
                self.current_position = (self.current_position[0], side_distance)
                # check if person is found
                found_person, data = await self.search(robot, perception)
                if found_person:
                    break
                # robot rotates
                await robot.rotate_base(-look_around_angle*self.angle_offset)
                self.current_rotation = -look_around_angle
                # check if person is found
                found_person, data = await self.search(robot, perception)
                if found_person:
                    break
                # robot rotates to other direction º45
                await robot.rotate_base(2*look_around_angle*self.angle_offset)
                self.current_rotation = look_around_angle
                # check if person is found
                found_person, data = await self.search(robot, perception)
                if found_person:
                    break
                # rotates back to -90
                await robot.rotate_base(-look_around_angle*self.angle_offset)
                self.current_rotation = -2*look_around_angle
                # check if person is found
                found_person, data = await self.search(robot, perception)
                if found_person:
                    break
                # calculate angle and distance to go back to original position
                angle_to_rotate = (135)*self.angle_offset
                distance_to_move = np.sqrt(side_distance**2 + (2*distance)**2)
                # 10. robot rotates and moves back to original position
                print("Robot is returning to the original position: ", angle_to_rotate, distance_to_move)
                await robot.rotate_base(-angle_to_rotate)
                await robot.move_base(distance_to_move, going_back_speed)
                await robot.rotate_base(-angle_to_rotate)
                self.current_position = (0, 0)
                self.current_rotation = 0
        return found_person, data
    



    def adjust_ambient_noise(self, duration):
        r = sr.Recognizer()
        with sr.Microphone() as source:
            r.adjust_for_ambient_noise(source, duration = duration)
        return r
    
    def listen_to_person(self, r):
        """
        Listen to the person speaking
        """
        transcription = None
        with sr.Microphone() as source:
            try:
                # 5 seconds that the recognizer will wait for a phrase to continue
                audio = r.listen(source, timeout=3, phrase_time_limit=6)
            except sr.WaitTimeoutError:
                print("Listening timed out while waiting for phrase to start")
                return None, 0, None
        # save audio just in case
        with open("conversation-script.wav", "wb") as f:
            f.write(audio.get_wav_data())
            rate, data = wavfile.read("conversation-script.wav")
            length = data.shape[0]/rate
            print("Audio length: ", length)
            # compute RMS
            data = data.astype(np.float64)
            rms = np.sqrt(np.mean(data**2))/100
            print("Audio RMS: ", rms)
            # get the text from the audio
            try:
                transcription_pt = r.recognize_google(audio, language='pt-PT')
                transcription_en = r.recognize_google(audio, language='en-US')
                if transcription_pt and not transcription_en:
                    transcription = transcription_pt
                elif transcription_en and not transcription_pt:
                    transcription = transcription_en
                else:
                    whole_transcription = "English: " + transcription_en + " or " + "Portuguese: " + transcription_pt
                    # final_transcription = self.model.transcription_use(whole_transcription)
                    # print("Final transcription: ", final_transcription)
                    # transcription = final_transcription
                    # use transcription with the most words
                    transcription = max(transcription_en, transcription_pt, key = lambda x: len(x.split()))
                print("Google Speech Recognition thinks you said: " + transcription_en + " or " + transcription_pt)
                return transcription, length, 'pt' if transcription == transcription_pt else 'en'
            except sr.UnknownValueError:
                print("Google Speech Recognition could not understand audio")
                return None, length, None
            except sr.RequestError as e:
                print("Could not request results from Google Speech Recognition service; {0}".format(e))

    async def frame_capturer(self, robot: navel.Robot, perception: navel.Perception, timeout: float = 0.5):
        """
        Continuously receive perception frames from the robot.

        Parameters:
        - robot (Robot): The robot object to interact with.
        - timeout (float): The maximum time to wait for a frame in seconds. Defaults to 1.
        This function will keep running until the connection is lost or an exception occurs.
        """
        while True:
            try:
                frame = await perception.next_frame(timeout=timeout)
                # Process the received frame here
                if frame.persons == []:
                    frame.persons = None
                # only append information about frame.persons
                self.frames.append(frame.persons)
                self.frame_times.append(time.time())
                # print("Received new frame %i at time %.2f" % (len(self.frames), self.frame_times[-1]))
                if len(self.frames) > self.maximum_frames:
                    self.frames.pop(0)
                    self.frame_times.pop(0)
            except TimeoutError:
                print("Timeout occurred, retrying...")
            except ConnectionAbortedError:
                print("Connection lost, stopping frame reception.")
                break

    async def get_frames(self, initial_time, final_time):
        """
        Get the frames between the initial and final time.
        """
        current_time = time.time()
        initial_index = bisect_left(self.frame_times, initial_time)
        final_index = bisect_right(self.frame_times, final_time)
        print("Time spent in getting the tolerance frames: ", time.time() - current_time)
        return self.frames[initial_index:final_index]
    
    def last_non_none(self, lst):
        for element in reversed(lst):
            if element is not None:
                return element
        return None  # Return None if all elements are None or list is empty

    def save_conversation_data(self, robot_script, robot_length, person_script, length, time, episode):
        """
        Save conversation data to a csv file
        """
        # only create first row if the file is empty
        if not os.path.exists('output_greeting/conversation_data.csv'):
            with open('output_greeting/conversation_data.csv', mode='w') as file:
                writer = csv.writer(file)
                writer.writerow(['robot', 'robot_length', 'user', 'user_length', 'timestamp', 'episode'])
                writer.writerow([robot_script, robot_length, person_script, length, time, episode])
        else:
            with open('output_greeting/conversation_data.csv', mode='a') as file:
                writer = csv.writer(file)
                writer.writerow([robot_script, robot_length, person_script, length, time, episode])


    async def conversation_script_infinite(self, robot: navel.Robot, perception: navel.Perception, person: navel.Person, episode):
        """
        Sends a message to the robot to perform a conversation script with a person. 
        
        Should we compare user IDs?
        """
        left_arm_choices = [0, 3, 5, 8, 10, 13, 15, 17]
        right_arm_choices = [0, 3, 5, 8, 10, 13, 15, 17]

        # Initial script to start the conversation
        r = self.adjust_ambient_noise(duration = 0.5)
        current_id = person.uuid
        if current_id != None:
            await robot.look_at_person(current_id, 1.0)
        initial_time = time.time()
        initial = random.choice(self.initial_scripts)
        if self.language == 'pt':
            await robot.say("<lang,pt1><rspd,120>" + initial)
        elif self.language == 'en':
            await robot.say("<lang,en1><rspd,95>" + initial)
        robot_length = time.time() - initial_time
        self.save_conversation_data(initial, robot_length, None, 0, time.time(), episode)
        # Conversation using LLM-backed model
        distance_flag = 0
        speech_flag = 0

        while True:
            left_arm = np.random.choice(left_arm_choices)
            right_arm = np.random.choice(right_arm_choices)
            # listen for audio
            user_input, length, language = self.listen_to_person(r)
            # check if the person is still there using tolerance frames
            tolerance_frames = await self.get_frames(0, time.time())
            detected_persons = self.last_non_none(tolerance_frames)
            # move arms
            await robot.rotate_arms(left_arm, right_arm)
            # check if user is still there
            if detected_persons == None:
                print("User not detected.")
                current_time = time.time()
                early_finish = random.choice(self.early_finish_script)
                if self.language == 'pt':
                    await robot.say("<lang,pt1><rspd,100>" + early_finish)
                elif self.language == 'en':
                    await robot.say("<lang,en1><rspd,90>" + early_finish)
                self.save_conversation_data(early_finish, time.time()-current_time, None, 0, time.time(), episode)
                break
            closest_person = min(detected_persons, key=lambda x: x.dist_mm)
            await robot.look_at_person(closest_person.uuid, 1.0)
            # if the person is there, check distance and audio
            distance = closest_person.dist_mm
            if distance > self.social_space and distance < self.maximum_space and user_input == None and distance_flag < 3:
                current_time = time.time()
                print("Too far away but still detectable.")
                repeat = random.choice(self.audio_repeat_script)
                if self.language == 'pt':
                    await robot.say("<lang,pt1><rspd,100>" +"Estás longe." + repeat)
                elif self.language == 'en':
                    await robot.say("<lang,en1><rspd,90>" "You're too far."+ repeat)
                self.save_conversation_data(repeat, time.time()-current_time, None, 0, time.time(), episode)
                distance_flag +=1
                speech_flag +=1
            # user too far away, break conversation
            elif distance > self.maximum_space:
                print("User too far away.")
                current_time = time.time()
                early_finish = random.choice(self.early_finish_script)
                if self.language == 'pt':
                    await robot.say("<lang,pt1><rspd,100>" + early_finish)
                elif self.language == 'en':
                    await robot.say("<lang,en1><rspd,90>" + early_finish)
                self.save_conversation_data(early_finish, time.time()-current_time, None, 0, time.time(), episode)
                break
            # user in correct distance but no audio obtained
            elif user_input == None and speech_flag < 5:
                print("No user audio but in correct distance.")
                current_time = time.time()
                repeat = random.choice(self.audio_repeat_script)
                if self.language == 'pt':
                    await robot.say("<lang,pt1><rspd,100>" + repeat)
                elif self.language == 'en':
                    await robot.say("<lang,en1><rspd,90>" + repeat)
                self.save_conversation_data(repeat, time.time()-current_time, None, 0, time.time(), episode)
                speech_flag += 1
            # user in correct distance and audio obtained
            elif user_input != None:
                print("User Input: ", user_input)
                print("Distance: ", distance)
                await robot.look_at_person(closest_person.uuid, 1.0)
                if language =='pt':
                    thinking_process = random.choice(self.thinking_script_pt)
                    await robot.say("<lang,pt1><rspd,100><vol,190>" + thinking_process)
                elif language == 'en':
                    thinking_process = random.choice(self.thinking_script)
                    await robot.say("<lang,en1><rspd,90>" + thinking_process)
                response = self.model.navel_use_no_tokens(user_input, MEMORY = 2)
                print("Response: ", response.content)
                current_time = time.time()
                await self.say(response.content)
                self.save_conversation_data(response.content, time.time()-current_time, user_input, length, time.time(), episode)
            # if nothing works, break the conversation
            else:
                # break the conversation
                print("User not detected.")
                current_time = time.time()
                early_finish = random.choice(self.early_finish_script)
                if self.language == 'pt':
                    await robot.say("<lang,pt1><rspd,100>" + early_finish)
                elif self.language == 'en':
                    await robot.say("<lang,en1><rspd,90>" + early_finish)
                self.save_conversation_data(early_finish, time.time()-current_time, None, 0, time.time(), episode)
                break

                




    async def conversation_script(self, robot: navel.Robot, perception: navel.Perception, person: navel.Person, episode):
        """
        Sends a message to the robot to perform a conversation script with a person. 
        
        Should we compare user IDs?
        """
        while True:
            current_id = person.uuid
            current_time = time.time()
            await robot.look_at_person(current_id, 1.0)
            r = self.adjust_ambient_noise() # adjust ambient noise before listening
            initial = random.choice(self.initial_scripts)
            await robot.say(initial)
            self.save_conversation_data(initial, None, 0, current_time, episode)
            # 1st script
            # check if the person is still there using tolerance frames
            time_spent = time.time()-current_time
            tolerance_frames = await self.get_frames(current_time + time_spent/2, current_time + time_spent)
            print("Tolerance Frames in 1st script: ", len(tolerance_frames))
            # if person is not there, break the loop
            detected_persons = self.last_non_none(tolerance_frames)
            if detected_persons == None:
                print("User not detected in 1st script")
                early_finish = random.choice(self.early_finish_script)
                robot.say(early_finish)
                self.save_conversation_data(early_finish, None, 0, time.time(), episode)
                break
            closest_person = min(detected_persons, key=lambda x: x.dist_mm)
            await robot.look_at_person(closest_person.uuid, 1.0)
            distance = closest_person.dist_mm
            # listen for audio
            user_input, length = self.listen_to_person(r)
            # if the person is there, check audio and distance
            if user_input == None or distance > self.middle_social_space:
                print("No user input or too far in 1st script")
                repeat = random.choice(self.audio_repeat_script)
                await robot.say(repeat)
                self.save_conversation_data(repeat, None, 0, time.time(), episode)
            else: # if the person is there and the audio is detected, continue the conversation
                print("User Input: ", user_input)
                print("Distance: ", distance)
                response = self.model.navel_use(user_input, MEMORY = 2)
                print("Response 1st Script: ", response.content)
                await self.say(response.content)
                self.save_conversation_data(response.content, user_input, length, time.time())
            # 2nd script
            user_input, length = self.listen_to_person(r)
            time_spent = time.time()-current_time
            print("Time spent in 2nd script: ", time_spent)
            print("Current Time 2nd script: ",  time.time())
            # check if the person is still there using tolerance frames
            tolerance_frames = await self.get_frames(0, time.time())
            print("Tolerance Frames in 2nd script: ", len(tolerance_frames))
            # if person is not there, break the loop
            detected_persons = self.last_non_none(tolerance_frames)
            if detected_persons == None:
                print("User not detected in 2nd script")
                early_finish = random.choice(self.early_finish_script)
                robot.say(early_finish)
                self.save_conversation_data(early_finish, None, 0, time.time(), episode)
                break
            closest_person = min(detected_persons, key=lambda x: x.dist_mm)
            await robot.look_at_person(closest_person.uuid, 1.0)
            # if the person is there, check audio and distance
            if user_input == None or distance > self.middle_social_space:
                print("No user input or too far in 2nd script")
                repeat = random.choice(self.audio_repeat_script)
                await robot.say(repeat)
                self.save_conversation_data(repeat, None, 0, time.time(), episode)
            else:
                print("User Input: ", user_input)
                print("Distance: ", distance)
                response = self.model.navel_use(user_input, MEMORY = 2)
                print("Response 2nd Script: ", response.content)
                await self.say(response.content)
                self.save_conversation_data(response.content, user_input, length, time.time(), episode)
            # 3rd script
            current_time = time.time()
            user_input, length = self.listen_to_person(r)
            time_spent = time.time()-current_time
            print("Time spent in 3rd script: ", time_spent)
            print("Current Time 3rd script: ",  time.time())
            # check if the person is still there using tolerance frames
            tolerance_frames = await self.get_frames(0, time.time())
            print("Tolerance Frames in 3rd script: ", len(tolerance_frames))
            detected_persons = self.last_non_none(tolerance_frames)
            if detected_persons == None:
                print("User not detected in 3rd script")
                early_finish = random.choice(self.early_finish_script)
                robot.say(early_finish)
                self.save_conversation_data(early_finish, None, 0, time.time(), episode)
                break
            closest_person = min(detected_persons, key=lambda x: x.dist_mm)
            await robot.look_at_person(closest_person.uuid, 1.0)
            # if the person is there, check audio and distance
            if user_input == None or distance > self.middle_social_space:
                print("No user input or too far in 3rd script")
                repeat = random.choice(self.audio_repeat_script)
                await robot.say(repeat)
                self.save_conversation_data(repeat, None, 0, time.time(), episode)
            else:
                print("User Input: ", user_input)
                print("Distance: ", distance)
                response = self.model.navel_use(user_input, MEMORY = 2)
                print("Response 3rd Script: ", response.content)
                await self.say(response.content)
                self.save_conversation_data(response.content, user_input, length, time.time(), episode)

            # 4th script
            current_time = time.time()
            user_input, length = self.listen_to_person(r)
            time_spent = time.time()-current_time
            print("Time spent in 4th script: ", time_spent)
            print("Current Time 4th script: ",  time.time())
            # check if the person is still there using tolerance frames
            tolerance_frames = await self.get_frames(0, time.time())
            print("Tolerance Frames in 4th script: ", len(tolerance_frames))
            # if person is not there, break the loop
            detected_persons = self.last_non_none(tolerance_frames)
            if detected_persons == None:
                print("User not detected in 4th script")
                early_finish = random.choice(self.early_finish_script)
                robot.say(early_finish)
                self.save_conversation_data(early_finish, None, 0, time.time(), episode)
                break
            closest_person = min(detected_persons, key=lambda x: x.dist_mm)
            await robot.look_at_person(closest_person.uuid, 1.0)
            # if the person is there, check audio and distance, and end the conversation regardless
            # END conversation script
            if user_input == None or distance > self.middle_social_space:
                print("No user input or too far in 4th script")
                end = random.choice(self.end_script)
                await robot.say(random.choice(self.end_script))
                self.save_conversation_data(end, None, 0, time.time(), episode)
                break
            else:
                print("User Input: ", user_input)
                print("Distance: ", distance)
                response = self.model.navel_use(user_input + str(self.end_conversation), MEMORY = 2)
                print("Response 4th Script: ", response.content)
                await self.say(response.content)
                self.save_conversation_data(response.content, user_input, length, time.time(), episode)
            await asyncio.sleep(0.5)
            break

    async def conversation_script_static(self, robot: navel.Robot, perception: navel.Perception, person: navel.Person):
        """
        Sends a message to the robot to perform a conversation script with a person. 
        
        Should we compare user IDs?
        """
        while True:
            current_id = person.uuid
            await robot.look_at_person(current_id, 1.0)
            r = self.adjust_ambient_noise() # adjust ambient noise before listening
            await robot.say(random.choice(self.initial_scripts))
            # 1st script
            # check if the person is still there, maximum waiting time is 1 seconds
            detected_perception = await perception.next_frame(1)
            # if person is not there, break the loop
            if not detected_perception.persons:
                await asyncio.sleep(1)
                print("User not detected in 1st script")
                robot.say(self.early_finish_script)
                break
            await robot.look_at_person(detected_perception.persons[0].uuid, 1.0)
            distance = detected_perception.persons[0].dist_mm
            # listen for audio
            user_input, length = self.listen_to_person(r)
            # if the person is there, check audio and distance
            if user_input == None or distance > self.middle_social_space:
                await asyncio.sleep(1)
                print("No user input or too far in 1st script")
                robot.say(self.early_finish_script)
                break
            # 2nd script (test LLM here)
            print("User Input: ", user_input)
            print("Distance: ", distance)
            response = self.model.navel_use(user_input, MEMORY = 2)
            print("Response 2nd Script: ", response.content)
            await self.say(response.content)
            # robot.say(random.choice(self.second_scripts))
            detected_perception = await perception.next_frame(1)
            # if person is not there, break the loop
            if not detected_perception.persons:
                await asyncio.sleep(1)
                print("User not detected in 2nd script")
                robot.say(self.early_finish_script)
                break
            await robot.look_at_person(detected_perception.persons[0].uuid, 1.0)
            distance = detected_perception.persons[0].dist_mm
            # listen for audio
            user_input, length = self.listen_to_person(r)
            # if the person is there, check audio and distance
            if user_input == None or distance > self.middle_social_space:
                await asyncio.sleep(1)
                print("No user input or too far in 2nd script")
                robot.say(self.early_finish_script)
                break
            # 3rd script
            print("User Input: ", user_input)
            print("Distance: ", distance)
            response = self.model.navel_use(user_input, MEMORY = 2)
            print("Response 3rd Script: ", response.content)
            await self.say(response.content)
            # robot.say(random.choice(self.third_scripts))
            detected_perception = await perception.next_frame(1)
            # if person is not there, break the loop
            if not detected_perception.persons:
                await asyncio.sleep(1)
                print("User not detected in 3rd script")
                robot.say(self.early_finish_script)
                break
            await robot.look_at_person(detected_perception.persons[0].uuid, 1.0)
            distance = detected_perception.persons[0].dist_mm
            # listen for audio
            user_input, length = self.listen_to_person(r)
            # if the person is there, check audio and distance
            if user_input == None or distance > self.middle_social_space:
                await asyncio.sleep(1)
                print("No user input or too far in 4th script")
                robot.say(self.early_finish_script)
                break
            # 4th script
            print("User Input: ", user_input)
            print("Distance: ", distance)
            response = self.model.navel_use(user_input + ". É o fim da conversa. Não me faças perguntas.", MEMORY = 2)
            print("Response 4th Script: ", response.content)
            await self.say(response.content)
            # END conversation script
            await asyncio.sleep(1)
            robot.say(random.choice(self.end_script))  
            break

    async def perform_action(self, robot: navel.Robot, action: str, person: navel.Person):
        """
        Maps the action to the corresponding behavior function of Navel.
        Add more if necessary
        Args:
            action: Action to map.
        """
        if action == 'glance':
            await self.glance(robot, person)
        elif action == 'gaze':
            await self.gaze(robot, person)
        elif action == 'gaze_and_smile':
            await self.gaze_and_smile(robot, person)
        elif action == 'gaze_and_wave':
            await self.gaze_and_wave(robot, person)
        elif action == 'gaze_wave_approach':
            await self.gaze_wave_approach(robot, person)
        elif action == 'gaze_and_approximate':
            await self.gaze_and_approximate(robot, person)
        elif action == 'gaze_speak':
            await self.gaze_speak(robot, person)
        elif action == 'gaze_approximate_speak':
            await self.gaze_approximate_speak(robot, person)
        elif action == 'gaze_in_front':
            await self.gaze_in_front(robot)
        elif action == 'frown':
            await self.frown(robot)
        elif action =='gaze_aversion':
            await self.gaze_aversion(robot, person)
        elif action == 'wave':
            await self.wave(robot, person)
        elif action == 'look_around':
            await self.look_around(robot, person)
        elif action == 'idle':
            await self.idle_behavior_look_around(robot)
        elif action == 'conversation_script':
            await self.conversation_script(robot, person)

    async def reset(self, robot: navel.Robot):
        """
        Resets the robot to its default state.
        """
        await robot.head_facial_expression(0, 0, 0, 0, 0, 0)
        await robot.head_mouth(0)
        await robot.head_eyelids(1, 1)
        await robot.look_at_cart(navel.CartSys3d(navel.CoordSystem(2), 1, 0, 0), 1.0)
        await robot.head_overlay(navel.Bryan(0, 0, 0))
        await robot.rotate_arms(0, 0)

        if self.distance_moved != 0:
            await robot.move_base(-self.distance_moved*0.001 + self.distance_offset, 0.2) # go back to original position after interaction episode
        self.distance_moved = 0 # reset distance moved

        
        # reset position and rotation state from idle behavior
        if self.current_position[1] == 0 and self.current_position[0] == 0 and abs(self.current_rotation)!=0:
            print("Rotating to reset position from static idle behavior")
            await robot.rotate_base(-self.current_rotation*self.angle_offset, 40)
        elif self.current_position[1] == 0 and abs(self.current_rotation) == 45:
            print("Rotating to reset position in 45º degree position, no Y-axis")
            print("Current Rotation and Position: ", self.current_rotation, self.current_position)
            await robot.rotate_base(3*self.current_rotation*self.angle_offset, 40)
            await robot.move_base(self.current_position[0], 0.2)
            await robot.rotate_base(-180*self.angle_offset, 40)

        elif self.current_position[1] == 0 and abs(self.current_rotation) == 0:
            print("Rotating to reset position in 0 degree position, no Y-axis")
            print("Current Rotation and Position: ", self.current_rotation, self.current_position)
            await robot.rotate_base(self.current_rotation*self.angle_offset, 40)
            await robot.move_base(-self.current_position[0], 0.2)
        elif self.current_position[1] == 0 and abs(self.current_rotation) == 30:
            print("Rotating to reset position in 30º degree, no Y-axis")
            print("Current Rotation and Position: ", self.current_rotation, self.current_position)
            await robot.rotate_base(5*self.current_rotation*self.angle_offset, 40)
            await robot.move_base(self.current_position[0], 0.2)
            await robot.rotate_base(-180*self.angle_offset, 40)
        elif self.current_position[1] == 0 and abs(self.current_rotation) == 90:
            print("Rotating to reset position in 90º degree, no Y-axis")
            print("Current Rotation and Position: ", self.current_rotation, self.current_position)
            await robot.rotate_base(self.current_rotation*self.angle_offset, 40)
            await robot.move_base(self.current_position[0], 0.2)
            await robot.rotate_base(-180*self.angle_offset, 40)
        elif self.current_position[1] == 0 and abs(self.current_rotation) == 135:
            print("Rotating to reset position in 135º degree, no Y-axis")
            print("Current Rotation and Position: ", self.current_rotation, self.current_position)
            await robot.rotate_base((self.current_rotation/3)*self.angle_offset, 40)
            await robot.move_base(self.current_position[0], 0.2)
            await robot.rotate_base(-180*self.angle_offset, 40)
        elif self.current_position[1] == 0 and abs(self.current_rotation) == 60:
            print("Rotating to reset position in 60º degree position no Y-axis")
            print("Current Rotation and Position: ", self.current_rotation, self.current_position)
            await robot.rotate_base(2*self.current_rotation*self.angle_offset, 40)
            await robot.move_base(self.current_position[0], 0.2)
            await robot.rotate_base(-180*self.angle_offset, 40)
        elif self.current_position[1] == 0 and abs(self.current_rotation) == 120:
            print("Rotating to reset position in 120º degree position no Y-axis")
            print("Current Rotation and Position: ", self.current_rotation, self.current_position)
            await robot.rotate_base((self.current_rotation/2)*self.angle_offset, 40)
            await robot.move_base(self.current_position[0], 0.2)
            await robot.rotate_base(-180*self.angle_offset, 40)
        elif abs(self.current_position[1])>0 and abs(self.current_rotation) == 45:
            print("Rotating to reset position in 45º degree position with Y-axis")
            print("Current Rotation and Position: ", self.current_rotation, self.current_position)
            angle_to_rotate = 4*self.current_rotation*self.angle_offset
            distance_to_move = np.sqrt(self.current_position[0]**2 + self.current_position[1]**2)
            await robot.rotate_base(angle_to_rotate, 40)
            await robot.move_base(distance_to_move, 0.2)
            await robot.rotate_base(angle_to_rotate, 40)
        elif abs(self.current_position[1])>0 and abs(self.current_rotation) == 90:
            print("Rotating to reset position in 90º degree position with Y-axis")
            print("Current Rotation and Position: ", self.current_rotation, self.current_position)
            angle_to_rotate = (self.current_rotation + self.current_rotation/2)*self.angle_offset
            distance_to_move = np.sqrt(self.current_position[0]**2 + self.current_position[1]**2)
            await robot.rotate_base(angle_to_rotate, 40)
            await robot.move_base(distance_to_move, 0.2)
            await robot.rotate_base(angle_to_rotate, 40)
        elif abs(self.current_position[1])>0 and abs(self.current_rotation) == 135:
            print("Rotating to reset position in 135º degree position with Y-axis")
            print("Current Rotation and Position: ", self.current_rotation, self.current_position)
            angle_to_rotate = (self.current_rotation-self.current_rotation/3)*self.angle_offset
            distance_to_move = np.sqrt(self.current_position[0]**2 + self.current_position[1]**2)
            await robot.rotate_base(angle_to_rotate, 40)
            await robot.move_base(distance_to_move, 0.2)
            await robot.rotate_base(angle_to_rotate, 40)
        elif abs(self.current_position[1])>0 and abs(self.current_rotation) == 45:
            print("Rotating to reset position in 45º degree position with Y-axis")
            print("Current Rotation and Position: ", self.current_rotation, self.current_position)
            angle_to_rotate = 4*self.current_rotation*self.angle_offset
            distance_to_move = np.sqrt(self.current_position[0]**2 + self.current_position[1]**2)
            await robot.rotate_base(angle_to_rotate, 40)
            await robot.move_base(distance_to_move, 0.2)
            await robot.rotate_base(angle_to_rotate, 40)
        elif abs(self.current_position[1])>0 and abs(self.current_rotation) == 60:
            print("Rotating to reset position in 60º degree position with Y-axis")
            print("Current Rotation and Position: ", self.current_rotation, self.current_position)
            angle_to_rotate = (75+self.current_rotation)*self.angle_offset
            distance_to_move = np.sqrt(self.current_position[0]**2 + self.current_position[1]**2)
            await robot.rotate_base(angle_to_rotate, 40)
            await robot.move_base(distance_to_move, 0.2)
            await robot.rotate_base(angle_to_rotate, 40)
        elif abs(self.current_position[1])>0 and abs(self.current_rotation) == 120:
            print("Rotating to reset position in 120º degree position with Y-axis")
            print("Current Rotation and Position: ", self.current_rotation, self.current_position)
            angle_to_rotate = (115+self.current_rotation)*self.angle_offset
            distance_to_move = np.sqrt(self.current_position[0]**2 + self.current_position[1]**2)
            await robot.rotate_base(angle_to_rotate, 40)
            await robot.move_base(distance_to_move, 0.2)
            await robot.rotate_base(angle_to_rotate, 40)
        self.current_position = (0, 0)
        self.current_rotation = 0
        print('Navel is resetting to its original state.')


async def main(model):
        
        async with navel.Robot() as robot:
            async with navel.Perception() as perception:
                while True: 
                    # await model.idle_behavior_look_around(robot, perception)
                    await robot.look_at_cart(navel.CartSys3d(navel.CoordSystem(2), 1, 0, 0), 1.0)

                    # await model.test_idle_behavior(robot, perception)
                    # perception_test = await robot.next_frame()
                    # if perception_test.persons:
                    #     person = perception_test.persons[0]   

                        # await model.conversation_script(robot, person)
                        # await model.perform_action(robot, 'gaze_wave_approach', person)
                        # await model.perform_action(robot, 'gaze_and_wave', person)
                        # await model.perform_action(robot, 'gaze_and_approximate', person)
                        # await model.perform_action(robot, 'gaze_speak', person)
                        # await model.perform_action(robot, 'gaze_approximate_speak', person)
                        # await model.perform_action(robot, 'gaze_and_smile', person)
                        # print('Found person!')
                    await asyncio.sleep(5)
                    await model.reset(robot)

if __name__ == "__main__":
    print("Functions for Behaviors from API")
    model = BehaviorModel()
    asyncio.run(main(model))
    