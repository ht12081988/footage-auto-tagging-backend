import torch
import torchvision
from torchvision.transforms import Compose, Lambda, Resize, CenterCrop
import json
import os
import urllib.request

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

def _load_x3d():
    import torch
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"[X3D] Instantiating X3D-S model on {device}...")
    model = torch.hub.load('facebookresearch/pytorchvideo', 'x3d_s', pretrained=True)
    model = model.to(device)
    model.eval()
    return model







# Import the Kinetics-400 classes from the local file
from kinetics_classes import KINETICS_400_CLASSES as kinetics_classes

# Mapping Kinetics-400 classes to our UI Tags
KINETICS_TO_UI_TAG = {}

# 1. Walking / Moving
for cls in [
    'walking', 'strolling', 'pacing', 'marching', 'walking the dog', 'walking through snow',
    'ice skating', 'skateboarding', 'hoverboarding', 'skiing crosscountry', 'playing ice hockey',
    'snowboarding', 'pushing car', 'pushing cart', 'pushing wheelchair', 'moving furniture',
    'biking through snow', 'crossing river', 'hockey stop', 'motorcycling'
]:
    KINETICS_TO_UI_TAG[cls] = "Walking / Moving"

# 2. Running / Sprinting
for cls in [
    'running', 'jogging', 'sprinting', 'running on treadmill'
]:
    KINETICS_TO_UI_TAG[cls] = "Running / Sprinting"

# 3. Falling / Stumbling
for cls in [
    'falling down', 'stumbling', 'slipping', 'sliding down', 'faceplanting', 'somersaulting'
]:
    KINETICS_TO_UI_TAG[cls] = "Falling / Stumbling"

# 4. Aggressive Posturing / Fighting
for cls in [
    'punching bag', 'punching person (boxing)', 'kicking (martial arts)', 'kicking field goal',
    'kicking soccer ball', 'side kick', 'wrestling', 'slapping', 'pushing', 'headbutting',
    'hitting baseball', 'arm wrestling', 'high kick', 'sword fighting'
]:
    KINETICS_TO_UI_TAG[cls] = "Aggressive Posturing / Fighting"

# 5. Sitting / Lying Down
for cls in [
    'sitting', 'lying down', 'getting up', 'kneeling', 'bending back'
]:
    KINETICS_TO_UI_TAG[cls] = "Sitting / Lying Down"

# 6. Climbing
for cls in [
    'climbing', 'climbing a rope', 'climbing ladder', 'climbing tree'
]:
    KINETICS_TO_UI_TAG[cls] = "Climbing"

# 7. Eating / Drinking
for cls in [
    'eating burger', 'eating cake', 'eating carrots', 'eating chips', 'eating doughnuts',
    'eating hotdog', 'eating ice cream', 'eating spaghetti', 'eating watermelon',
    'drinking', 'drinking beer', 'drinking shots', 'tasting beer', 'tasting food', 'dining'
]:
    KINETICS_TO_UI_TAG[cls] = "Eating / Drinking"

# 8. Clapping / Cheering
for cls in [
    'clapping', 'applauding', 'cheering', 'celebrating', 'cheerleading', 'high five'
]:
    KINETICS_TO_UI_TAG[cls] = "Clapping / Cheering"

# 9. Jumping / Erratic Movement
for cls in [
    'jumping', 'jumping jacks', 'skipping rope', 'vault', 'pole vault', 'high jump', 'long jump', 'triple jump',
    'hopscotch', 'swinging legs'
]:
    KINETICS_TO_UI_TAG[cls] = "Jumping / Erratic Movement"

# 10. Behaving Suspiciously
for cls in [
    'searching pockets', 'texting', 'using phone', 'carrying heavy items', 'crawling', 'crawling baby',
    'sneaking', 'tapping pen', 'using remote controller (not gaming)'
]:
    KINETICS_TO_UI_TAG[cls] = "Behaving Suspiciously"

# 11. Playing Sports & Athletics
for cls in [
    'archery', 'bench pressing', 'bobsledding', 'bouncing on trampoline', 'bowling',
    'bungee jumping', 'canoeing or kayaking', 'capoeira', 'cartwheeling', 'clean and jerk', 'deadlifting',
    'disc golfing', 'diving cliff', 'dodgeball', 'doing aerobics', 'dribbling basketball', 'drop kicking',
    'dunking basketball', 'exercising arm', 'exercising with an exercise ball', 'front raises', 'golf chipping',
    'golf driving', 'golf putting', 'gymnastics tumbling', 'hammer throw', 'hula hooping', 'hurdling',
    'hurling (sport)', 'ice climbing', 'ice fishing', 'javelin throw', 'jetskiing', 'juggling soccer ball',
    'jumping into pool', 'kitesurfing', 'long jump', 'lunge', 'paragliding', 'parasailing', 'parkour',
    'passing American football (in game)', 'passing American football (not in game)', 'playing badminton',
    'playing basketball', 'playing cricket', 'playing kickball', 'playing paintball', 'playing squash or racquetball',
    'playing tennis', 'playing volleyball', 'riding mechanical bull', 'roller skating', 'sailing',
    'shooting basketball', 'shooting goal (soccer)', 'shot put', 'ski jumping', 'skiing (not slalom or crosscountry)',
    'skiing slalom', 'skydiving', 'slacklining', 'snorkeling', 'snowkiting', 'snowmobiling',
    'springboard diving', 'squat', 'surfing crowd', 'surfing water', 'swimming backstroke', 'swimming breast stroke',
    'swimming butterfly stroke', 'swinging on something', 'trapezing', 'water skiing', 'water sliding',
    'windsurfing', 'yoga', 'catching or throwing baseball', 'catching or throwing frisbee', 'catching or throwing softball',
    'pull ups', 'push up', 'scuba diving', 'situp', 'sled dog racing', 'snatch weight lifting', 'tai chi',
    'throwing axe', 'throwing ball', 'throwing discus', 'tobogganing', 'zumba'
]:
    KINETICS_TO_UI_TAG[cls] = "Playing Sports & Athletics"

# 12. Playing Musical Instruments
for cls in [
    'air drumming', 'beatboxing', 'busking', 'drumming fingers', 'playing accordion', 'playing bagpipes',
    'playing bass guitar', 'playing cello', 'playing clarinet', 'playing cymbals', 'playing didgeridoo',
    'playing drums', 'playing flute', 'playing guitar', 'playing harmonica', 'playing harp', 'playing keyboard',
    'playing organ', 'playing piano', 'playing recorder', 'playing saxophone', 'playing trombone',
    'playing trumpet', 'playing ukulele', 'playing violin', 'playing xylophone', 'recording music', 'singing',
    'strumming guitar', 'tapping guitar'
]:
    KINETICS_TO_UI_TAG[cls] = "Playing Musical Instruments"

# 13. Engaging in Hobbies & Crafts
for cls in [
    'abseiling', 'arranging flowers', 'balloon blowing', 'bookbinding', 'braiding hair', 'brush painting',
    'carving pumpkin', 'clay pottery making', 'decorating the christmas tree', 'drawing', 'dying hair',
    'folding paper', 'getting a tattoo', 'holding snake', 'knitting', 'making jewelry', 'making snowman',
    'origami', 'petting animal (not cat)', 'petting cat', 'playing cards', 'playing chess', 'playing monopoly',
    'playing poker', 'reading book', 'reading newspaper', 'rock scissors paper', 'shuffling cards',
    'sign language interpreting', 'solving rubik cube', 'spinning poi', 'spray painting', 'unboxing', 'writing',
    'catching fish', 'contact juggling', 'flying kite', 'juggling balls', 'juggling fire', 'playing controller',
    'ripping paper', 'weaving basket'
]:
    KINETICS_TO_UI_TAG[cls] = "Engaging in Hobbies & Crafts"

# 14. Doing Household Chores
for cls in [
    'baking cookies', 'breading or breadcrumbing', 'cleaning gutters', 'cleaning pool',
    'cleaning shoes', 'cleaning toilet', 'cleaning windows', 'cooking chicken', 'cooking egg',
    'cooking on campfire', 'cooking sausages', 'doing laundry', 'doing nails', 'egg hunting',
    'feeding birds', 'feeding fish', 'feeding goats', 'flipping pancake', 'folding clothes', 'folding napkins',
    'frying vegetables', 'grinding meat', 'making a cake', 'making a sandwich', 'making bed', 'making pizza',
    'making sushi', 'making tea', 'mopping floor', 'opening bottle', 'opening present', 'peeling apples',
    'peeling potatoes', 'scrambling eggs', 'setting table', 'sharpening knives', 'shoveling snow',
    'sweeping floor', 'tossing salad', 'tying bow tie', 'tying knot (not on a tie)', 'tying tie',
    'washing dishes', 'watering plants', 'wrapping present', 'barbequing', 'cleaning floor', 'cutting pineapple',
    'cutting watermelon', 'ironing', 'stomping grapes'
]:
    KINETICS_TO_UI_TAG[cls] = "Doing Household Chores"

# 15. Performing Manual Labor
for cls in [
    'assembling computer', 'bee keeping', 'bending metal', 'blasting sand', 'blowing glass', 'blowing leaves',
    'building cabinet', 'building shed', 'changing oil', 'changing wheel', 'checking tires', 'chopping wood',
    'digging', 'driving car', 'driving tractor', 'extinguishing fire', 'fixing hair', 'garbage collecting',
    'grooming dog', 'grooming horse', 'laying bricks', 'milking cow', 'mowing lawn', 'planting trees',
    'plastering', 'pumping gas', 'riding camel', 'riding elephant', 'riding mountain bike', 'riding mule',
    'riding or walking with horse', 'riding scooter', 'riding unicycle', 'rock climbing', 'sanding floor',
    'sharpening pencil', 'shearing sheep', 'shining shoes', 'shredding paper', 'spraying', 'trimming trees',
    'unloading truck', 'using computer', 'using segway', 'welding', 'counting money', 'picking fruit'
]:
    KINETICS_TO_UI_TAG[cls] = "Performing Manual Labor"

# 16. Grooming / Personal Care
for cls in [
    'applying cream', 'bandaging', 'blowing nose', 'brushing hair', 'brushing teeth', 'cracking neck',
    'crying', 'curling hair', 'cutting nails', 'filling eyebrows', 'gargling', 'getting a haircut',
    'massaging back', 'massaging feet', 'massaging legs', "massaging person's head", 'shaving head',
    'shaving legs', 'smoking', 'smoking hookah', 'sneezing', 'sniffing', 'taking a shower',
    'trimming or shaving beard', 'washing feet', 'washing hair', 'washing hands', 'waxing back',
    'waxing chest', 'waxing eyebrows', 'waxing legs', 'yawning', 'stretching arm', 'stretching leg'
]:
    KINETICS_TO_UI_TAG[cls] = "Grooming / Personal Care"

# 17. Socializing / Interacting
for cls in [
    'answering questions', 'auctioning', 'baby waking up', 'bartending', 'belly dancing', 'breakdancing',
    'carrying baby', 'finger snapping', 'giving or receiving award', 'headbanging', 'hugging',
    'jumpstyle dancing', 'kissing', 'krumping', 'laughing', 'news anchoring', 'presenting weather forecast',
    'pumping fist', 'riding a bike', 'robot dancing', 'salsa dancing', 'shaking hands', 'shaking head',
    'sticking tongue out', 'swing dancing', 'tango dancing', 'tap dancing', 'testifying', 'tickling',
    'tossing coin', 'training dog', 'waiting in line', 'whistling', 'blowing out candles', 'country line dancing',
    'dancing ballet', 'dancing charleston', 'dancing gangnam style', 'dancing macarena'
]:
    KINETICS_TO_UI_TAG[cls] = "Socializing / Interacting"

# Image transformations for X3D
# X3D expects input shape: [batch_size, channels, frames, height, width]
# Pre-trained on 16 frames of size 160x160 for x3d_s.
transform = Compose([
    Lambda(lambda x: x / 255.0), # Normalize [0, 255] to [0, 1]
    # Normalize with Kinetics mean/std
    Lambda(lambda x: x - torch.tensor([0.45, 0.45, 0.45]).view(3, 1, 1, 1)),
    Lambda(lambda x: x / torch.tensor([0.225, 0.225, 0.225]).view(3, 1, 1, 1)),
])

from model_manager import model_manager

def get_x3d_model():
    return model_manager.get_model("x3d_s", _load_x3d, required_vram_mb=300)

def predict_action(clip_tensor):
    """
    Args:
        clip_tensor: A tensor of shape (C, T, H, W) where T is frames (usually 16).
                     Should be in [0, 255] and resized to 160x160.
    Returns:
        (best_ui_tag, confidence) or (None, 0.0)
    """
    model = get_x3d_model()
    if not model:
        return None, 0.0

    # 1. Transform
    # Convert from (C, T, H, W) to match torchvision transforms expectations if needed.
    # We will assume clip_tensor is already (C, T, H, W) and size 160x160.
    inputs = transform(clip_tensor).unsqueeze(0).to(device)
    
    # 2. Forward pass
    with torch.no_grad():
        preds = model(inputs)
    
    # 3. Softmax and top-1
    post_act = torch.nn.Softmax(dim=1)
    preds = post_act(preds)
    pred_classes = preds.topk(k=5).indices[0]
    pred_probs = preds.topk(k=5).values[0]
    
    best_tag = None
    best_prob = 0.0
    
    # Debug: print the top 5 kinetics labels and their probabilities
    debug_str = "X3D Top 5: "
    for i in range(5):
        idx = int(pred_classes[i])
        prob = float(pred_probs[i])
        if idx < len(kinetics_classes):
            debug_str += f"{kinetics_classes[idx]} ({prob*100:.1f}%), "
    print(debug_str)
    
    # Check top 5 for a mapped class
    for i in range(5):
        idx = int(pred_classes[i])
        prob = float(pred_probs[i])
        if idx < len(kinetics_classes):
            kinetics_label = kinetics_classes[idx]
            
            # Map it or pass the raw label through (capitalized)
            mapped_tag = KINETICS_TO_UI_TAG.get(kinetics_label, kinetics_label.title())
            
            # Require at least 15% confidence for a top-5 hit
            if prob > 0.15 and prob > best_prob:
                best_tag = mapped_tag
                best_prob = prob
    return best_tag, best_prob
