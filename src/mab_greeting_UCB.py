import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os
import time

# Set the hyperparameters
alpha = 0.1  # learning rate (step size)
epsilon = 0.5  # exploration rate (epsilon-greedy algorithm for exploration-exploitation trade-off)
N = 100 # number of data points
policy = 'max_happy'
file_name = 'mab_data.csv'
decay_rate = 0.98

class MultiArmedBandit:
    def __init__(self, action_space, epsilon, alpha, decay_rate, increase_rate, policy, file, user_file, before_file, previous_q_values = None, previous_epsilon = None, previous_action_count = None, previous_episode = 0, history_reward = None, history = None):
        self.action_space = action_space
        self.alpha = alpha
        self.decay_rate = decay_rate
        self.increase_rate = increase_rate
        if previous_q_values is not None:
            self.q_values = previous_q_values
            self.epsilon = previous_epsilon
            self.action_counts = previous_action_count
            self.current_episode = previous_action_count.sum() # current_episode
            self.history = history
            self.history_rewards = history_reward

        else:
            self.q_values = np.zeros(len(action_space))
            self.epsilon = epsilon
            self.action_counts = np.zeros(len(action_space))
            self.current_episode = 0
            self.history = []
            self.history_rewards = []
            

        self.policy = policy
        self.file = file
        self.before_file = before_file
        self.reward_size = 4 # number of possible rewards (mutual gaze, smile, proxemics, speech detection)
        self.reward = np.zeros(self.reward_size)
        self.navel_head_position = np.array([0, 0, -1])

        # thresholds for rewards (mutual gaze and proxemics)
        self.gaze_threshold = 0.85 # threshold for mutual gaze
        self.overlap_threshold = 0.9 # threshold for mutual gaze
        self.social_distance = [1000, 1500] # in mm # social and public distance
        self.personal_distance = [100, 1000] # in mm # intimate and personal distance
        self.user_file = user_file
        self.exploitation_flag = False

        # UCB algorithm Sliding Window
        
        self.tau = 50 # window size for UCB algorithm (number of last actions to consider)
        self.B = 2 # exploration parameter for UCB algorithm (upper bound of the reward) - defines exploration-exploitation trade-off
        self.xi = 0.1 # exploration term weight for UCB algorithm (positive constant)
        self.ucb_values = np.zeros(len(action_space))
    
    def return_action_space(self, i):
        return self.action_space[i]
        
    def choose_action(self):
        '''
        Choose an action based on the epsilon-greedy algorithm.
        '''
        if self.policy == 'epsilon_greedy':
            if np.random.rand() < self.epsilon:
                return np.random.choice(len(self.action_space))
            else:
                return np.argmax(self.q_values)
        elif self.policy == 'epsilon_adaptive':
            if np.random.rand() < self.epsilon:
                self.exploitation_flag = False
                return np.random.choice(len(self.action_space))
            else:
                self.exploitation_flag = True
                return np.argmax(self.q_values)
        elif self.policy == 'ucb':
            return self.choose_action_ucb()
        elif self.policy =='sliding_ucb':
            return self.choose_action_sliding_ucb()

    def update_q_values(self, action, reward):
        '''
        Update the q-values based on the reward received.
        '''
        self.action_counts[action] += 1
        self.q_values[action] += self.alpha * (reward - self.q_values[action])
        self.epsilon *= self.decay_rate
        self.current_episode += 1
        return self.current_episode

    def update_q_values_adaptive(self, action, reward):
        '''
        Update the q-values based on the reward received.
        '''
        current_episode = self.update_q_values(action, reward)
        if reward == 0 and self.exploitation_flag:
            self.epsilon *= self.increase_rate
        return current_episode
    
    def choose_action_ucb(self):
        ''' Choose an action based on the standard Upper Confidence Bound (UCB) algorithm. '''
        total_counts = self.action_counts.sum()
        if total_counts == 0:
            return np.random.choice(len(self.action_space))
        for i in range(len(self.action_space)):
            if self.action_counts[i] == 0:
                return i
            else:
                exploitation = self.q_values[i]
                exploration = self.B * np.sqrt(np.log(total_counts) / self.action_counts[i])
                self.ucb_values[i] = exploitation + exploration
        return np.argmax(self.ucb_values)
    
    def choose_action_sliding_ucb(self):
        total_counts = self.action_counts.sum()
        if total_counts == 0:
            return np.random.choice(len(self.action_space)) # choose a random action if no action has been taken
        # obtain recent history of actions/rewards
        recent_history = self.history[-self.tau:]
        # convert recent_history to a list of strings
        recent_history = [int(action_index) for action_index in recent_history]
        recent_rewards = self.history_rewards[-self.tau:]
        print("Recent History: ", recent_history)
        print("Recent Rewards: ", recent_rewards)

        for i in range(len(self.action_space)):
            # calculate how many times the action i has been taken in the recent history
            N_tau = recent_history.count(i)
            print(N_tau)
            if N_tau == 0:
                self.ucb_values[i] = np.inf # ensure each action is taken at least once in the window
            else:
                # compute the sliding window Q-value for action i
                Q_tau = np.mean([reward for action, reward in zip(recent_history, recent_rewards) if action == i])
                # compute the exploration term
                exploration = self.B * np.sqrt((self.xi * np.log(max(total_counts, self.tau))) / N_tau)
                # N_tau can contain 0s, which leads to nan in Q_tau
                # Then the value of Q_tau+exploration should be +inf, because the sum
                # in Q_tau vanishes. Doing so also makes the corresponding action
                # to be chosen automatically, because for all i,
                # Q_tau_t(gamma, i) >= 0 and N_tau_t(gamma, i) >= 0.
                # this is what this line does:
                bound = np.nan_to_num(Q_tau+exploration, copy=False, nan=np.inf)
                # update the UCB value for action i
                self.ucb_values[i] = bound
                print("Action: ", i, "Q_tau: ", Q_tau, "Exploration: ", exploration, "Bound: ", bound)

        return np.argmax(self.ucb_values)   

    def update_q_values_UCB_algorithm(self, action, reward):
        ''' Update the q-values based on the reward received using the UCB algorithm. '''
        self.update_q_values(action, reward)
    
    def update_q_values_sliding_UCB_algorithm(self, action_index, reward):
        ''' Update the q-values based on the reward received using the sliding window UCB algorithm. '''
        self.update_q_values(action_index, reward)
        self.history.append(action_index)
        self.history_rewards.append(reward)
        if len(self.history) > self.tau:
            self.history.pop(0)
            self.history_rewards.pop(0)
        return self.current_episode

    def mutual_gaze_reward(self, gaze_overlap, gaze_dict, head_orientation):
        '''
        Calculate the reward based on the mutual gaze between the user and the robot.

        gaze_overlap: float, the overlap between the user's gaze and the robot's gaze
        gaze_dict: dict, the user's gaze direction in the camera frame
        head_orientation: dict, the user's head orientation in the camera frame

        return: int, the reward value
        '''
        x = gaze_dict.x
        y = gaze_dict.y
        z = gaze_dict.z
        gaze_direction = np.array([x, y, z]) # 3-D Cartesian Vector user gaze direction
        psi = head_orientation.x
        theta = head_orientation.y
        phi = head_orientation.z
        dot_product = np.dot(gaze_direction, self.navel_head_position)
        # Compute the rotation matrix R from Bryan angles
        R_z_psi = np.array([
            [np.cos(psi), -np.sin(psi), 0],
            [np.sin(psi), np.cos(psi), 0],
            [0, 0, 1]
        ])
        R_x_theta = np.array([
            [1, 0, 0],
            [0, np.cos(theta), -np.sin(theta)],
            [0, np.sin(theta), np.cos(theta)]
        ])
        R_z_phi = np.array([
            [np.cos(phi), -np.sin(phi), 0],
            [np.sin(phi), np.cos(phi), 0],
            [0, 0, 1]
        ])
        # Compute the rotation matrix R of user head
        R = np.dot(R_z_psi, np.dot(R_x_theta, R_z_phi))
        # compute user gaze direction to the robot's coordinate system (camera frame)
        gaze_rotated = np.dot(np.linalg.inv(R), gaze_direction)
        # print(gaze_rotated)
        # check alignment between user gaze and robot gaze
        dot_product_rotated = np.dot(gaze_direction, gaze_rotated)
        # print('Inverse R Dot Product (Gaze Overlap):  ', dot_product_rotated)
        # print('Gaze Overlap: ', gaze_overlap)
        # print('Gaze Direction to Camera Frame - [0 0 1]: ', dot_product)
        # check if its mutual gaze
        if (gaze_overlap >self.overlap_threshold and dot_product > self.overlap_threshold) or dot_product_rotated > self.gaze_threshold: 
            reward = 1
        else:
            reward = 0
        return reward
    
    def smile_reward(self, current_expressions):
        current_expressions = {'happy': current_expressions.happy, \
                               'neutral': current_expressions.neutral, \
                                'sad': current_expressions.sad, \
                                'surprise': current_expressions.surprise, \
                                'anger': current_expressions.anger}
        
        max_emotion = max(current_expressions, key=current_expressions.get)
        if max_emotion == 'happy':
            reward = 1
        else:
            reward = 0
        return reward
    
    def proxemics_reward(self, distance):
        # print("Proxemics distance: ", distance)
        if distance >= self.personal_distance[0] and distance <= self.social_distance[0]:
            reward = 1
        else:
            reward = 0
        return reward
    
    def analyze_frames(self, frames):
        # check for every frame
        current_time = time.time()
        mutual_gazes = []
        smile_flag = False
        proxemics_reward = 0
        smile_reward = 0
        current_expression = None
        closest_person = None
        for frame in frames:
            if frame != None:
                # choose the closest person in the frame
                print(len(frame))
                if len(frame)>1:
                    closest_person = min(frame, key=lambda x: x.dist_mm)
                else:
                    closest_person = frame[0]
                # mutual gaze reward - when the trend of the frames is mutual gaze
                mutual_gaze = self.mutual_gaze_reward(closest_person.gaze_overlap, closest_person.gaze, closest_person.head_position)
                mutual_gazes.append(mutual_gaze)
                # smile reward - when at least one frame has a smile
                if smile_flag == False:
                    smile_reward = self.smile_reward(closest_person.facial_expression)
                    current_expression = closest_person.facial_expression
                    smile_flag = True
                # proxemics reward - the last frame that has the closest person
                proxemics_reward = self.proxemics_reward(closest_person.dist_mm)
            else:
                # if there is no person in the frame, mutual gaze is not possible
                mutual_gazes.append(0)
        print("Time spent in analyzing frames: ", time.time() - current_time)
        mutual_gaze_reward = max(mutual_gazes,key=mutual_gazes.count)
        print("Mutual gazes: " , mutual_gazes)
        print("Rewards (mutual, smile, proxemics): ", mutual_gaze_reward, smile_reward, proxemics_reward)
        return mutual_gaze_reward, smile_reward, proxemics_reward, closest_person, current_expression
    

    def update_reward(self, mutual_gaze_reward, smile_reward, proxemics_reward, speech_reward):
        self.reward[0] = mutual_gaze_reward
        self.reward[1] = smile_reward
        self.reward[2] = proxemics_reward
        self.reward[3] = speech_reward
    
    def get_episode(self):
        return self.current_episode
    def save_before_data(self, action, person, timestamp, episode):
        # extract relevant data from person object
        if person:
            head_position = [person.head_position.x, person.head_position.y, person.head_position.z]
            gaze_direction = [person.gaze.x, person.gaze.y, person.gaze.z]
            bounding_box = [person.face.x1, person.face.y1, person.face.x2, person.face.y2] 
            gaze_overlap = person.gaze_overlap  
            distance = person.dist_mm
            id = person.uuid
        else:
            head_position = None
            gaze_direction = None
            bounding_box = None
            gaze_overlap = None
            distance = None
            id = None

        action_index = self.action_space.index(action)    
        data = {
            'action': [action],
            'action_index': action_index,
            'head_position': [head_position],
            'gaze_direction': [gaze_direction],
            'gaze_overlap': [gaze_overlap],
            'user_distance': [distance],
            'face_box': [bounding_box],
            'ID': id,
            'timestamp': [timestamp],
            'episode': [episode]
            }
        df = pd.DataFrame(data)
        # only write the header if the file is empty
        file_exists = os.path.isfile(self.before_file)
        df.to_csv(self.before_file, mode='a', header=not file_exists, index=False)

    def save_interaction_data(self, action, person, timestamp, episode): 
        # extract relevant data from person object
        head_position = [person.head_position.x, person.head_position.y, person.head_position.z]
        gaze_direction = [person.gaze.x, person.gaze.y, person.gaze.z]
        bounding_box = [person.face.x1, person.face.y1, person.face.x2, person.face.y2]        
        # if any reward is 1, the episode is successful
        if 1 in self.reward:
            final_reward = 1
        else:
            final_reward = 0
        action_index = self.action_space.index(action)
        # prepare the data dictionary
        data = {
                'action': [action],
                'action_index': action_index, 
                'reward': [self.reward.tolist()],
                'final_reward': [final_reward],
                'q_values': [self.q_values.tolist()],
                'action_counts': [self.action_counts.tolist()],
                'epsilon': [self.epsilon],
                'head_position': [head_position],
                'gaze_direction': [gaze_direction],
                'gaze_overlap': [person.gaze_overlap],
                'user_distance': [person.dist_mm],
                'face_box': [bounding_box],
                'ID': [person.uuid],
                'timestamp': [timestamp],
                'episode': [episode]
            }
        if self.policy == 'ucb' or self.policy == 'sliding_ucb':
            data['ucb_values'] = [self.ucb_values.tolist()]

        df = pd.DataFrame(data)
        self.reward = np.zeros(self.reward_size) # reset the reward after each episode
        # only write the header if the file is empty
        file_exists = os.path.isfile(self.file)
        df.to_csv(self.file, mode='a', header=not file_exists, index=False)


    
    def save_detection_data(self, person, timestamp):
        # extract relevant data from person object
        head_position = [person.head_position.x, person.head_position.y, person.head_position.z]
        gaze_direction = [person.gaze.x, person.gaze.y, person.gaze.z]
        bounding_box = [person.face.x1, person.face.y1, person.face.x2, person.face.y2]
        # prepare the data dictionary
        data = {
            'head_position': [head_position],
            'gaze_direction': [gaze_direction],
            'gaze_overlap': [person.gaze_overlap],
            'user_distance': [person.dist_mm],
            'face_box': [bounding_box],
            'ID': [person.uuid],
            'timestamp': [timestamp]
        }
        df = pd.DataFrame(data)
        # only write the header if the file is empty
        file_exists = os.path.isfile(self.user_file)
        df.to_csv(self.user_file, mode='a', header=not file_exists, index=False)

# This simulates the Multi-Armed Bandit problem
if __name__ == "__main__":
    algorithm = MultiArmedBandit([0, 1, 2, 3], epsilon, alpha, decay_rate, 0.1, policy, file_name, 'mab_data_all.csv')

    