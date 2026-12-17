import torch
import torch.nn as nn

class DummyActionModel(nn.Module):
    def __init__(self, num_classes=400):
        super(DummyActionModel, self).__init__()
        # Input shape: (N, C, T, V, M) -> (Batch, Channels, Frames, Joints, Persons)
        # N=1, C=3 (x,y,score), T=30, V=18, M=1
        
        self.fc1 = nn.Linear(3 * 30 * 18, 128)
        self.fc2 = nn.Linear(128, num_classes)

    def forward(self, x):
        # Flatten everything except batch
        x = x.view(x.size(0), -1)
        x = torch.relu(self.fc1(x))
        x = self.fc2(x)
        return x

model = DummyActionModel()
model.eval()

# Create dummy input
dummy_input = torch.randn(1, 3, 30, 18, 1)

# Export the model
torch.onnx.export(model,               
                  dummy_input,         
                  "action_model.onnx", 
                  export_params=True,  
                  opset_version=12,    
                  do_constant_folding=True,
                  input_names = ['input'], 
                  output_names = ['output'],
                  dynamic_axes={'input' : {0 : 'batch_size'}, 
                                'output' : {0 : 'batch_size'}})

print("Dummy ONNX model created successfully: action_model.onnx")
