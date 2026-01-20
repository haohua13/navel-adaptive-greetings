import navel
import numpy as np
import asyncio
# import text2emotion as te
# from textblob import TextBlob
from openai import OpenAI
import pandas as pd
from scipy import signal
import time
from collections import deque
import os

async def main(model):        
    async with navel.Robot() as robot:
            while True:    
                perception = await robot.next_frame()
                persons = perception.persons
                if (len(persons) > 0):
                    for i in range(len(persons)):
                        emotions = model.analyze_person_expressions(persons[i])
                        gaze_overlap = model.analyze_person_gaze(persons[i])

                        # mimic the detected facial expressions
                        await robot.head_facial_expression(neutral = emotions['neutral'][0], happy = emotions['happy'][0], sad = emotions['sad'][0], surprise = emotions['surprise'][0], anger = emotions['anger'][0])
                        await robot.head_mouth(openness = emotions['surprise'][0])
                        # here we implement the Multi-armed bandit algorithm to learn the behavior model


class MedianFilter:
    def __init__(self, window_size=5):
        self.window_size = window_size
        self.history = {
            'neutral': deque(maxlen=window_size),
            'happy': deque(maxlen=window_size),
            'sad': deque(maxlen=window_size),
            'surprise': deque(maxlen=window_size),
            'anger': deque(maxlen=window_size)
        }

    def update(self, expressions):
        for emotion in self.history:
            self.history[emotion].append(expressions[emotion][0])
        return {emotion: [np.median(self.history[emotion])] for emotion in self.history}
    
    def clear(self):
        self.history = {
            'neutral': deque(maxlen=self.window_size),
            'happy': deque(maxlen=self.window_size),
            'sad': deque(maxlen=self.window_size),
            'surprise': deque(maxlen=self.window_size),
            'anger': deque(maxlen=self.window_size)
        }

class FacialRecognizer():
    def __init__(self, file, window_size = 5):
        # self.client = OpenAI(api_key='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', \
        #                      organization='org-3hcWUFkDOTbep1qfcCf9C9B0')
        
        self.emotion_prompt = "Given the conversation history, analyze the text for underlying emotions and output a \
            dictionary representing the distribution of emotions. The last sentence of the conversation history is the most important.\
            Ensure that the sum of the values in the dictionary is 1. \
            The emotion categories to consider are 'neutral', 'happy', 'sad', 'surprise', and 'anger'. \
            Use the provided dictionary structure {'neutral': 0, 'happy': 0, 'sad': 0, 'surprise': 0, 'anger': 0} \
            and update the values accordingly based on the detected emotions.\
            EXAMPLE1:\
            \
            'role': 'system', 'content': 'You are a helpful assistant. You will give responses using less than 100 tokens. Answer in a consistent style.'\
            'role': 'user', 'content': 'What is a social robotics?'\
            'role': 'assistant', 'content': 'Social robotics is a field that combines robotics and social science to create robots that can interact with humans in a social way.'\
            'role': 'user', 'content': 'What is the goal of social robotics?'\
            'role': 'assistant', 'content': 'The goal of social robotics is to create robots that can assist humans in a variety of tasks, such as healthcare, education, and entertainment.'\
            \
            Emotions:\
            {'neutral': 0.9, 'happy': 0.1, 'sad': 0, 'surprise': 0, 'anger': 0}\
            END OF EXAMPLE1\
            EXAMPLE2:\
            \
            'role': 'system', 'content': 'You are a helpful assistant. You will give responses using less than 100 tokens. Answer in a consistent style.'\
            'role': 'user', 'content': 'I am sad. Can you help me?'\
            'role': 'assistant', 'content': 'I am sorry to hear that. I am always here to help.'\
            'role': 'user', 'content': 'Thank you. What should I do to improve my mood?'''\
            'role': 'assistant', 'content': 'I can try to cheer you up.'\
            \
            Emotions:\
            {'neutral': 0.15, 'happy': 0, 'sad': 0.85, 'surprise': 0, 'anger': 0}\
            END OF EXAMPLE2\
            "
    
        # initialize textBlob
        self.polarity = 0
        self.subjectivity = 0


        # initialize facial expression data
        self.raw_emotion_data = pd.DataFrame()
        self.filtered_emotion_data = pd.DataFrame()
        self.eye_gaze_data = pd.DataFrame()
        self.total_raw_emotion_data = pd.DataFrame()
        self.gaze_overlap = pd.DataFrame()
        self.filtered_gaze_overlap = pd.DataFrame()

        self.median_filter = MedianFilter(window_size=window_size)

        self.file = file

    def smooth_expressions(self, person):
        expressions = person.facial_expression
        smoothed_expressions = self.median_filter.update(expressions)
        return smoothed_expressions
    
    def analyze_expressions(self, person):
        expressions = person.facial_expression
        return expressions
    
    def clear_filter(self):
        self.median_filter.clear()

    def analyze_person_expressions(self, person, window_size = 15):
        expressions = person.facial_expression
        emotion_df = pd.DataFrame({'neutral': expressions.neutral, 'happy': expressions.happy, 'sad': expressions.sad, 'surprise': expressions.surprise, 'anger': expressions.anger})
        capture_time = time.time()
        emotion_with_time = pd.DataFrame({'neutral': expressions.neutral, 'happy': expressions.happy, 'sad': expressions.sad, 'surprise': expressions.surprise, 'anger': expressions.anger, 'timestamp': capture_time})

        self.raw_emotion_data = pd.concat([self.raw_emotion_data, emotion_df], ignore_index=True, axis = 0)
        self.total_raw_emotion_data = pd.concat([self.total_raw_emotion_data, emotion_with_time], ignore_index=True)

        if len(self.raw_emotion_data) > window_size: 
            self.raw_emotion_data = self.raw_emotion_data.iloc[1:]
            
        if len(self.raw_emotion_data) >= window_size:
            filtered_emotion = self.raw_emotion_data.apply(lambda x: signal.medfilt(x, kernel_size=window_size))
            self.filtered_emotion_data = pd.concat([self.filtered_emotion_data, filtered_emotion.tail(1)], ignore_index=True)
        else: 
            self.filtered_emotion_data = pd.concat([self.filtered_emotion_data, emotion_df], ignore_index=True)

        print(emotion_df)
        # print(self.raw_emotion_data)
        print(self.filtered_emotion_data.tail(1))
        # return emotion_df
        return self.filtered_emotion_data.tail(1)
    
    def analyze_person_gaze(self, person, window_size = 15):
        # analyze emotion_df
        gaze_overlap = person.gaze_overlap # can be considered as a engagement metric
        eye_gaze = person.gaze
        head_position = person.head_position

        self.gaze_overlap = pd.concat([self.gaze_overlap, gaze_overlap], ignore_index=True, axis = 0)
        if len(self.gaze_overlap) > window_size:
            self.gaze_overlap = self.gaze_overlap.iloc[1:]
        if len(self.gaze_overlap) >= window_size:
            filtered_gaze_overlap = self.gaze_overlap.apply(lambda x: signal.medfilt(x, kernel_size=window_size))
            self.filtered_gaze_overlap = pd.concat([self.filtered_gaze_overlap, filtered_gaze_overlap.tail(1)], ignore_index=True)
        else:
            self.filtered_gaze_overlap = pd.concat([self.filtered_gaze_overlap, gaze_overlap], ignore_index=True)
        
        value = pd.DataFrame({'eye_gaze_x': eye_gaze.x, 'eye_gaze_y': eye_gaze.y, 'eye_gaze_z': eye_gaze.z, 'head_position_x': head_position.x, 'head_position_y': head_position.y, 'head_position_z': head_position.z, 'gaze_overlap': gaze_overlap}, index=[0])
        self.eye_gaze_data = pd.concat([self.eye_gaze_data, value], ignore_index=True, axis = 0)
        # return gaze_overlap 
        return self.filtered_gaze_overlap.tail(1)
    

    def save_data(self):
        # convert time to month-day-hour-minute
        time = pd.Timestamp.now().strftime('%m%d%H%M')
        self.total_raw_emotion_data.to_csv('output/raw_emotion_data_'+ time +'.csv')
        self.filtered_emotion_data.to_csv('output/filtered_emotion_data_'+ time +'.csv')
        # append eye gaze, head position, and overlap data to the same csv file
        self.eye_gaze_data.to_csv('output/eye_gaze_data_'+ time +'.csv')

    def analyze_text(self, text):
        # blob = TextBlob(text)
        # self.polarity = blob.polarity
        # self.subjectivity = blob.subjectivity
        # self.text_emotions = te.get_emotion(text)
        pass

    def save_raw_expressions(self, expressions, capture_time):
        # convert expressions to a pandas dataframe
        data = pd.DataFrame({'neutral': expressions.neutral, 'happy': expressions.happy, 'sad': expressions.sad, 'surprise': expressions.surprise, 'anger': expressions.anger, 'time': capture_time}, index = [0])
        file_exists = os.path.isfile(self.file)
        data.to_csv(self.file, mode='a', header=not file_exists, index=False)


if __name__ == "__main__":
    os.makedirs('output', exist_ok = True)
    file = 'output/raw_emotion_data.csv'
    model = FacialRecognizer(file) 
    # input = "I am trying to understand what is artificial intelligence."
    # this estimates emotion based on the received text.
    # model.analyze_text(input)



    # run to emulate the detected user's facial expressions


    asyncio.run(main(model))



    
    