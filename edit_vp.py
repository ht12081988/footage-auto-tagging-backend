import sys

def refactor_video_processing(filepath):
    with open(filepath, 'r', encoding='utf-8') as f:
        content = f.read()

    # 1. Add pothole_frame_interval
    target1 = """        rtdetr_framerate = getattr(video, 'rtdetr_framerate', 1)
        frame_interval = max(1, int(fps / rtdetr_framerate) if rtdetr_framerate > 0 else int(fps))"""
    
    replace1 = """        rtdetr_framerate = getattr(video, 'rtdetr_framerate', 1)
        frame_interval = max(1, int(fps / rtdetr_framerate) if rtdetr_framerate > 0 else int(fps))
        
        pothole_framerate = getattr(video, 'pothole_framerate', 1)
        pothole_frame_interval = max(1, int(fps / pothole_framerate) if pothole_framerate > 0 else int(fps))"""
        
    if target1 in content:
        content = content.replace(target1, replace1)
    else:
        print("Target 1 not found.")

    # 2. Add loop conditions
    target2 = """            if current_frame % frame_interval == 0:
                timestamp_sec = current_frame / fps"""
    replace2 = """            do_general = (current_frame % frame_interval == 0)
            do_pothole = process_pothole and (current_frame % pothole_frame_interval == 0)

            if do_general or do_pothole:
                timestamp_sec = current_frame / fps"""
    if target2 in content:
        content = content.replace(target2, replace2)
    else:
        print("Target 2 not found.")

    # 3. Add do_general to BLIP
    target3 = "if process_semantic and vector_service and pil_img is not None:"
    replace3 = "if do_general and process_semantic and vector_service and pil_img is not None:"
    content = content.replace(target3, replace3)

    # 4. Add do_general to Fire
    target4 = "if process_fire and fire_model is not None:"
    replace4 = "if do_general and process_fire and fire_model is not None:"
    content = content.replace(target4, replace4)

    # 5. Add do_general to Violence
    target5 = "if process_violence and violence_model is not None:"
    replace5 = "if do_general and process_violence and violence_model is not None:"
    content = content.replace(target5, replace5)

    # 6. Add do_general to Weapon
    target6 = "if process_weapon and weapon_model is not None:"
    replace6 = "if do_general and process_weapon and weapon_model is not None:"
    content = content.replace(target6, replace6)

    # 7. Add do_general to Fall
    target7 = "if process_fall and fall_model is not None:"
    replace7 = "if do_general and process_fall and fall_model is not None:"
    content = content.replace(target7, replace7)

    # 8. Add do_pothole to Pothole
    target8 = "if process_pothole and pothole_model is not None:"
    replace8 = "if do_pothole and pothole_model is not None:"
    content = content.replace(target8, replace8)

    # 9. Add do_general to PaliGemma
    target9 = "if process_zeroshot and vector_service and target_classes and pil_img is not None:"
    replace9 = "if do_general and process_zeroshot and vector_service and target_classes and pil_img is not None:"
    content = content.replace(target9, replace9)

    # 10. Add do_general to main model tracking
    target10 = """                if model is not None:
                    # Use .track()"""
    replace10 = """                if do_general and model is not None:
                    # Use .track()"""
    content = content.replace(target10, replace10)

    # 11. Add do_general to PIL image creation
    target11 = "if (process_semantic or process_zeroshot) and vector_service:"
    replace11 = "if do_general and (process_semantic or process_zeroshot) and vector_service:"
    content = content.replace(target11, replace11)

    # 12. Fix the batch commit logic at the end of loop
    target12 = """            # Batch commit every 10 processed frames to reduce DB round-trips
            if current_frame % frame_interval == 0:"""
    replace12 = """            # Batch commit every 10 processed frames to reduce DB round-trips
            if do_general or do_pothole:"""
    content = content.replace(target12, replace12)

    with open(filepath, 'w', encoding='utf-8') as f:
        f.write(content)
        
    print("Refactoring applied successfully.")

if __name__ == "__main__":
    refactor_video_processing("e:/Pro/Footage Auto Tagging/backend/video_processing.py")
