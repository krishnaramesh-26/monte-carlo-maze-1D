import random
import math

class OneDMaze:
    def __init__(self):
        self.start_pos = 0
        self.goal_pos = 4
        self.reset()
    def reset(self):
        self.position = self.start_pos
        return self.position
    def step(self, action):
        #Action: 0 = left, 1 = right
        if action == 0:
            self.position = max(0, self.position - 1) #so you do not go below the start line if you go left at the start
        elif action == 1:
            self.position = min(self.goal_pos,self.position + 1) #so you dont overshoot end line
        else:
            raise ValueError("invalid action")
        
        #reward and termination
        if self.position == self.goal_pos:
            return self.position, 1.0, True
        else:
            return self.position,0.0,False
        
    def render(self):
        maze = [""] * 5
        maze[self.goal_pos] = "G"
        maze[self.position] = "A"
        print("|" + "|".join(maze) + "|")

class Policy:
    def __init__(self):
        
        """First we initialise all the thetas to 0, 
        these are the parameters of the policy"""     
        self.theta = {
            0: 0.0,
            1: 0.0,
            2: 0.0,
            3: 0.0
        }

    def sigmoid(self,x): #normalises number to a probability
        return 1/(1+math.exp(-x))
    
    def action_probs(self,state): #Actions we can take
        p_right = self.sigmoid(self.theta[state]) #converts the theta value into a probability
        return {
            0: 1-p_right, #LEFT
            1: p_right #RIGHT
        }
    def sample_action(self,state):
        probs = self.action_probs(state)
        return 1 if random.random() < probs[1] else 0