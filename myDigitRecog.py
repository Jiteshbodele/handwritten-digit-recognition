import torch
from torchvision import datasets
import numpy as np


BatchSize=60
LearningRate=0.001
Epoch=40

class ANN():
    def __init__(self):
        self.batchsize=BatchSize
        self.layers=[784,512,512,10]
        self.NumOfLayers=len(self.layers)
        self.biases=[np.random.randn(x,1)for x in self.layers[1:]]
        self.weights=[np.random.randn(y,x) for x,y in zip(self.layers[:-1],self.layers[1:])]


    def forward(self,input):
        for w,b in zip(self.weights[:-1],self.biases[:-1]):
            input=sigmoid(np.add(np.dot(w,input),b)) 

        wLast=self.weights[-1]
        bLast=self.biases[-1]

        output=softmax(np.add(np.dot(wLast,input),bLast))

        return output

        
    def backPropogation(self,x,y):
        gdBiases=[np.zeros(b.shape) for b in self.biases]
        gdWeights=[np.zeros(w.shape) for w in self.weights]  #to store the gradients

        weightedinputs=[] #array to store all z of different layers 
        activation=x
        activations=[x] #array to store activations of different layers

        for w,b in zip(self.weights,self.biases):
            z=np.dot(w,activation)+b
            weightedinputs.append(z)
            activation=sigmoid(z)
            activations.append(activation)

        #for last layer
        delta=(activations[-1] - y) * sigmoidDeriv(weightedinputs[-1])#shape(10*1)
        gdBiases[-1]=delta  #shape (10*1)
        gdWeights[-1]=np.dot(delta,activations[-2].transpose()) #shape  (10*1)x(1*512)=(10*512)


        #for hidden layers
        for l in range(2,self.NumOfLayers):
            delta=np.dot(self.weights[-l+1].transpose(),delta)*sigmoidDeriv(weightedinputs[-l])  #shape  [(512*10) x (10*1)] * (512*1) = (512*1)
            gdBiases[-l]=delta  #shape (512*1)
            gdWeights[-l]=np.dot(delta,activations[-l-1].transpose())  #shape (512*1) x (1*512) =(512,512)


        #update weights and baises
        self.weights=[w-(LearningRate/self.batchsize)*gdw for w,gdw in zip(self.weights,gdWeights)]
        self.biases=[b-(LearningRate/self.batchsize)*gdb for b,gdb in zip(self.biases,gdBiases)]


    
    def train(self,x,y):
        for i in range(Epoch):
            print(f"Epoch {i+1}:")    
            for i in range(0,len(x),self.batchsize):
                xBatch=x[i:i+self.batchsize]
                yBatch=y[i:i+self.batchsize]
                self.trainOneBatch(xBatch,yBatch)

            print("----------------------------------------------")

        print("training is done!")



    def trainOneBatch(self,xBatch,yBatch):
        pass



    def test(self,input):
        correct =0
        incorrect=0

        for expected,predicted in input:
            self.forward()

            if predicted==expected:
                correct=correct+1
            else:
                incorrect=incorrect+1

        accuracy=(correct/(correct+incorrect))*100

        print(f"accuracy is {accuracy}%")
            



def softmax(x): # subtract max(x) for numerical stability
    exp_x = np.exp(x - np.max(x)) 
    return exp_x / np.sum(exp_x)

def loss(predicted, expected,batchsize):
    loss= (expected-predicted)**2
    return np.add(loss)/batchsize


def sigmoid(z):
    return 1/(1+np.exp(-z))

def sigmoidDeriv(z):
    return sigmoid(z)*(1-sigmoid(z))



    
mynet=ANN()


dataset