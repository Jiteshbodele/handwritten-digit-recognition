import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets
from torchvision.transforms import ToTensor



# download datasets
# create DataLoader
# build model 
# train 
# save trained model

batchSize=64
epochs=20
learningRate=0.001

class FeedForward(nn.Module):
    def __init__(self):               #defines all the layers in network
        super().__init__()
        self.flatten=nn.Flatten()
        self.denseLayers =nn.Sequential(
            nn.Linear(28*28,256),
            nn.ReLU(),
            nn.Linear(256,10)
        )
        self.softmax=nn.Softmax(dim=1)  #takes all the 10 values that we predicted for 10 numbers and transforms them in such a way that when we add them up, we get 1

    def forward(self,inputData):    #specify the data flow between the layers
        flattenedData=self.flatten(inputData)
        logits=self.denseLayers(flattenedData)
        prediction=self.softmax(logits)
        return prediction



def download_mnist():
    trainData=datasets.MNIST(
        root="data" ,
        download=True,
        train=True,
        transform=ToTensor()   # transform -> allows us to apply some sort of operation on dataset .
                               # ToTensor -> each value is normalize between 0 and 1
    )
    testData=datasets.MNIST(
        root="data", 
        download=True,
        train=False,
        transform=ToTensor()   
    )
    return trainData,testData



def trainOneEpoch(model,dataLoader,lossFun,optimizer,device):
    for inputs,targets in dataLoader:
        inputs, targets=inputs.to(device),targets.to(device)


        #calculate loss
        predictions=model(inputs)
        loss=lossFun(predictions,targets)


        #backpropogate loss and update weights

        optimizer.zero_grad()  #optimizer is gonna calculate the gradient  and save ;   what happens it saves the gradient at each iteration : now what we want to do, at each iteratoin(each batch) we want to reset gradient so we apply .zero_grad 
        loss.backward()  #applies backpropogation
        optimizer.step() #updates the weights

    print(f"loss : {loss.item()}") # printing the loss for last batch that we have


def train(model,dataLoader,lossFun,optimizer,device,epochs):
    for i in range(epochs) :
        print(f"epoch {i+1} :")
        trainOneEpoch(model,dataLoader,lossFun,optimizer,device)
        print("------------------------------------------")

    print("Training is done !")
    

if __name__== "__main__":

    # download MNIST dataset
    trainData, _ =download_mnist()
    print("downloaded")


    #create a data loader 
    trainDataLoader=DataLoader(trainData,batch_size=batchSize)  #DataLoader is the class that wrapes up the data in dataset to fetch the data in batches.   The dataLoader is an iterable object


    #build model

    if torch.cuda.is_available():
        device="cuda"
    else:
        device="cpu"

    print(f"using {device} device")
    feedForwardNet=FeedForward().to(device)


    #instantiate lossFunction and optimizer
    lossFun=nn.CrossEntropyLoss()
    optimizer=torch.optim.Adam(feedForwardNet.parameters(), lr=learningRate)

    #train model
    train(feedForwardNet,trainDataLoader,lossFun,optimizer,device,epochs)


    #store the model
    torch.save(feedForwardNet.state_dict(),"feedForwardNet.pth")  #here feedForwardNet.state_dict() --> state_dict() is the python dictionary that has all the info regarding layers,and parameters that have been trained 
                                                                #"feedForwardNet.pth"  -->  path at which we want to store our model
    print("train and saved model at feedForwardNet.pth")