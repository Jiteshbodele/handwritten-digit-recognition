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

class CNNNetwork(nn.Module):
    def __init__(self):
        super().__init__()
     

        self.con1=nn.Sequential(
           nn.Conv2d(
               in_channels=1,
               out_channels=32,#this means we are applying 32 filter
               kernel_size=3,
               stride=1,
               padding=1
           ),
           nn.ReLU(),
           nn.MaxPool2d(kernel_size=2)
        )

        self.con2=nn.Sequential(
           nn.Conv2d(
               in_channels=32,
               out_channels=64, 
               kernel_size=3,
               stride=1,
               padding=1
           ),
           nn.ReLU(),
           nn.MaxPool2d(kernel_size=2)
        ) 

        self.flatten=nn.Flatten() 

        self.denselayer=nn.Sequential(
           nn.Linear(7*7*64,512),    
           nn.ReLU(),
           nn.Linear(512,512),
           nn.ReLU(),
           nn.Linear(512,10)
           
           )


    def forward(self,inputData):
        x=self.con1(inputData)
        x=self.con2(x)
        x=self.flatten(x)
        logits=self.denselayer(x)
        return logits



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
    totalLoss=0
    for inputs,targets in dataLoader:
        inputs, targets=inputs.to(device),targets.to(device)


        #calculate loss
        predictions=model(inputs)
        loss=lossFun(predictions,targets)


        #backpropogate loss and update weights

        optimizer.zero_grad()  #optimizer is gonna calculate the gradient  and save ;   what happens it saves the gradient at each iteration : now what we want to do, at each iteratoin(each batch) we want to reset gradient so we apply .zero_grad 
        loss.backward()  #applies backpropogation
        optimizer.step() #updates the weights

        totalLoss += loss.item() 
    avgLoss = totalLoss / len(dataLoader) 
    print(f"average loss : {avgLoss:.4f}")# printing the avrage loss for the batch

     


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
    CNN=CNNNetwork().to(device)


    #instantiate lossFunction and optimizer
    lossFun=nn.CrossEntropyLoss()
    optimizer=torch.optim.Adam(CNN.parameters(), lr=learningRate)

    #train model
    train(CNN,trainDataLoader,lossFun,optimizer,device,epochs)


    #store the model
    torch.save(CNN.state_dict(),"CNN.pth")  #here CNN.state_dict() --> state_dict() is the python dictionary that has all the info regarding layers,and parameters that have been trained 
                                                                #"CNN.pth"  -->  path at which we want to store our model
    print("train and saved model at CNN.pth")
