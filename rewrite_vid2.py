import os

def rewrite_video_task_yolos():
    file_path = r"e:\Pro\Footage Auto Tagging\backend\video_processing.py"
    with open(file_path, "r", encoding="utf-8") as f:
        content = f.read()
        
    old_code = """        fire_model = None
        violence_model = None
        weapon_model = None
        fall_model = None
        pothole_model = None
        
        base_dir = os.path.dirname(__file__)
        
        if process_fire:
            model_path = os.path.join(base_dir, 'yolov8-fire.pt')
            if os.path.exists(model_path):
                fire_model = YOLO(model_path)
            else:
                print(f"[ERROR] Fire model not found at {model_path}.")
                
        if process_violence:
            model_path = os.path.join(base_dir, 'yolov8-violence.pt')
            if os.path.exists(model_path):
                violence_model = YOLO(model_path)
            else:
                print(f"[ERROR] Violence model not found at {model_path}.")
                
        if process_weapon:
            model_path = os.path.join(base_dir, 'yolov8-weapon.pt')
            if os.path.exists(model_path):
                weapon_model = YOLO(model_path)
            else:
                print(f"[ERROR] Weapon model not found at {model_path}.")
                
        if process_fall:
            model_path = os.path.join(base_dir, 'yolov8-fall.pt')
            if os.path.exists(model_path):
                fall_model = YOLO(model_path)
            else:
                print(f"[ERROR] Fall model not found at {model_path}.")
                
        if process_pothole:
            model_path = os.path.join(base_dir, 'Ht-pothole-segments.pt')
            if os.path.exists(model_path):
                pothole_model = YOLO(model_path)
            else:
                print(f"[ERROR] Pothole model not found at {model_path}.")"""

    new_code = """        fire_model = None
        violence_model = None
        weapon_model = None
        fall_model = None
        pothole_model = None
        
        base_dir = os.path.dirname(__file__)
        from model_manager import model_manager
        
        def _load_yolo(model_filename):
            from ultralytics import YOLO
            return YOLO(os.path.join(base_dir, model_filename))
        
        if process_fire:
            if os.path.exists(os.path.join(base_dir, 'yolov8-fire.pt')):
                fire_model = model_manager.get_model("yolo_fire", lambda: _load_yolo('yolov8-fire.pt'), required_vram_mb=150)
            else:
                print("[ERROR] Fire model not found.")
                
        if process_violence:
            if os.path.exists(os.path.join(base_dir, 'yolov8-violence.pt')):
                violence_model = model_manager.get_model("yolo_violence", lambda: _load_yolo('yolov8-violence.pt'), required_vram_mb=150)
            else:
                print("[ERROR] Violence model not found.")
                
        if process_weapon:
            if os.path.exists(os.path.join(base_dir, 'yolov8-weapon.pt')):
                weapon_model = model_manager.get_model("yolo_weapon", lambda: _load_yolo('yolov8-weapon.pt'), required_vram_mb=150)
            else:
                print("[ERROR] Weapon model not found.")
                
        if process_fall:
            if os.path.exists(os.path.join(base_dir, 'yolov8-fall.pt')):
                fall_model = model_manager.get_model("yolo_fall", lambda: _load_yolo('yolov8-fall.pt'), required_vram_mb=150)
            else:
                print("[ERROR] Fall model not found.")
                
        if process_pothole:
            if os.path.exists(os.path.join(base_dir, 'Ht-pothole-segments.pt')):
                pothole_model = model_manager.get_model("yolo_pothole", lambda: _load_yolo('Ht-pothole-segments.pt'), required_vram_mb=150)
            else:
                print("[ERROR] Pothole model not found.")"""

    content = content.replace(old_code, new_code)
    
    with open("rewrite_temp_vid2.py", "w", encoding="utf-8") as f:
        f.write(content)

if __name__ == '__main__':
    rewrite_video_task_yolos()
