


def prepare_manifest(data_dir, output_dir):
    """
    Prepares the manifest file for ASR training.

    Args:
        data_dir (str): Path to the directory containing the raw data.
        output_dir (str): Path to the directory where the manifest file will be saved.
        Prepare JSON manifest from audio files and their transcriptions.
    """
    import os
    import json

    manifest = []
    for root, _, files in os.walk(data_dir):
        for file in files:
            if file.endswith('.wav'):
                audio_path = os.path.join(root, file)
                transcription_path = audio_path.replace('.wav', '.txt')
                
                if os.path.exists(transcription_path):
                    with open(transcription_path, 'r') as f:
                        transcription = f.read().strip()
                    
                    speaker_id = os.path.basename(root)
                    duration = get_audio_duration(audio_path)  # Implement this function as needed

                    manifest.append({
                        "audio_path": audio_path,
                        "text": transcription,
                        "speaker_id": speaker_id,
                        "duration": duration
                    })

    os.makedirs(output_dir, exist_ok=True)
    manifest_path = os.path.join(output_dir, 'manifest.json')
    