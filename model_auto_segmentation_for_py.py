import firebase_admin
from firebase_admin import db, credentials, storage
import os.path
import glob
import numpy as np
import vggish_input
import librosa
import librosa.display
import matplotlib.pyplot as plt
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
import vggish_params
import time
import logging
from datetime import datetime

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler('ai_model_log.txt')
    ]
)
logger = logging.getLogger(__name__)

# Initialize Firebase (only once)
try:
    cwd = 'C:/Users/Jack/workspace/app_for_dysphagia/swallow_app/'
    cred = credentials.Certificate(cwd + "project-dysphagia-firebase-adminsdk-1ae27-232b1529af.json")
    firebase_admin.initialize_app(cred, {
        'storageBucket': 'project-dysphagia.appspot.com',
        'databaseURL': 'https://project-dysphagia-default-rtdb.firebaseio.com'
    })
    logger.info("Firebase initialized successfully")
except Exception as e:
    logger.error(f"Firebase initialization error: {e}")

# Get storage bucket
bucket = storage.bucket()

# Sound Onset detection
import soundfile as sf
import librosa
import audioop
import math 

# Define a small constant to avoid log(0)
_EPSILON = 1e-10

# 定義目標採樣率為4kHz
TARGET_SAMPLE_RATE = 4000

def calculate_energy_single_channel(data, sample_width):
    """Calculate the energy of mono audio data. Energy is computed as:
    .. math:: energy = 20 \log(\sqrt({1}/{N}\sum_{i}^{N}{a_i}^2)) % # noqa: W605
    where `a_i` is the i-th audio sample and `N` is the number of audio samples
    in data.
    Parameters
    ----------
    data : bytes
        single-channel audio data.
    sample_width : int
        size in bytes of one audio sample.
    Returns
    -------
    energy : float
        energy of audio signal.
    """
    energy_sqrt = max(audioop.rms(data, sample_width), _EPSILON)
    return 20 * math.log10(energy_sqrt)

def sound_event_detect_dB(audio_path, threshold=1.6, stop = 0.9):
    # Load the audio file
    y, sr = librosa.load(audio_path, sr=None, mono=True)  # Ensure the audio is mono

    # Define frame length and hop length
    frame_length = 1024
    hop_length = 512

    # Convert the audio samples to bytes
    y_bytes = (y * 32767).astype(np.int16).tobytes()
    sample_width = 2  # 16-bit samples, so sample width is 2 bytes

    # Calculate energy for each frame
    energy = []
    for i in range(0, len(y_bytes) - frame_length * sample_width, hop_length * sample_width):
        frame = y_bytes[i:i + frame_length * sample_width]
        energy.append(calculate_energy_single_channel(frame, sample_width))

    energy = np.array(energy)
    threshold = np.mean(energy) + threshold * np.std(energy)

    # Calculate the time for each frame
    times = librosa.frames_to_time(np.arange(len(energy)), sr=sr, hop_length=hop_length)

    # Output energy values
    #for time, e in zip(times, energy):
    #    print(f"Time: {time:.2f}s, Energy: {e:.5f}")

    # Detect sound events based on the threshold
    sound_events = energy > threshold
    # Output detected events
    count = 1
    temp = 0
    time_events = []
    for i, event in enumerate(sound_events):
        if event and i>0 and sound_events[i-1]!=True:
            if times[i]-times[temp] > stop: #stop 2 seconds for detection
                #print(f"{count}. Sound event detected at time {times[i]:.2f} seconds")
                time_events.append(times[i])
                count += 1
                temp = i
    return time_events

# Function to create and load the model (done once outside the loop)
def create_model():
    logger.info("Creating and loading model...")
    vggish_model = Sequential()

    # Block 1
    vggish_model.add(Conv2D(64, (3, 3), activation='relu', padding='same', name='conv1', 
                           input_shape=(vggish_params.NUM_FRAMES, vggish_params.NUM_BANDS, 1), trainable=True))
    vggish_model.add(MaxPooling2D(padding='same', name='pool1'))

    # Block 2
    vggish_model.add(Conv2D(128, (3, 3), activation='relu', padding='same', name='conv2', trainable=True))
    vggish_model.add(MaxPooling2D(padding='same', name='pool2'))

    # Block 3
    vggish_model.add(Conv2D(256, (3, 3), activation='relu', padding='same', name='conv3/conv3_1', trainable=True))
    vggish_model.add(Conv2D(256, (3, 3), activation='relu', padding='same', name='conv3/conv3_2', trainable=True))
    vggish_model.add(MaxPooling2D(padding='same', name='pool3'))

    # Block 4
    vggish_model.add(Conv2D(512, (3, 3), activation='relu', padding='same', name='conv4/conv4_1', trainable=True))
    vggish_model.add(Conv2D(512, (3, 3), activation='relu', padding='same', name='conv4/conv4_2', trainable=True))
    vggish_model.add(MaxPooling2D(padding='same', name='pool4'))

    # FC block
    vggish_model.add(Flatten(name='flatten_'))
    vggish_model.add(Dense(4096, activation='relu', name='fc1/fc1_1'))
    vggish_model.add(Dropout(0.5))
    vggish_model.add(Dense(512, activation='relu', name='fc1/fc1_2'))
    vggish_model.add(Dropout(0.25))
    vggish_model.add(Dense(2, activation='softmax', name='fc2'))
    
    return vggish_model

# Function to process audio and make predictions
def process_audio_file(file_path):
    try:
        all_examples = []
        for f in glob.glob(file_path):
            # 檢查文件是否存在且大小不為零
            if not os.path.exists(f) or os.path.getsize(f) == 0:
                logger.error(f"File {f} does not exist or is empty")
                return None, None
                
            # 檢查文件是否可以讀取為音頻
            try:
                data, sr = sf.read(f, dtype='float32')
                if len(data) == 0:
                    logger.error(f"Audio file {f} contains no data")
                    return None, None
                    
                # 如果採樣率高於4kHz，進行降採樣處理
                if sr > TARGET_SAMPLE_RATE:
                    logger.info(f"Resampling audio from {sr}Hz to {TARGET_SAMPLE_RATE}Hz")
                    data = librosa.resample(data, orig_sr=sr, target_sr=TARGET_SAMPLE_RATE)
                    sr = TARGET_SAMPLE_RATE
                    logger.info(f"Resampling completed. New sample rate: {sr}Hz")
                
            except Exception as e:
                logger.error(f"Failed to read audio file {f}: {e}")
                return None, None
                
            # 檢測聲音事件
            time_events = sound_event_detect_dB(f)
            
            # 如果沒有檢測到聲音事件，返回預設值
            if not time_events:
                logger.warning(f"No sound events detected in file {f}")
                return [0], []  # 返回預設值，表示正常吞嚥
                
            segments = []
            for i in time_events:
                second = int(sr*i)
                if second + sr <= len(data):  # 確保不會超出數組範圍
                    segments.append(data[second:second+sr])
                
            # 如果沒有有效的音頻段，返回預設值
            if not segments:
                logger.warning("No valid audio segments found")
                return [0], []
                
            tmp_all_examples = []
            for seg in segments:
                try:
                    ex = vggish_input.waveform_to_examples(seg, sr)
                    if ex.size > 0:  # 確保轉換後的數據不為空
                        tmp_all_examples.append(np.reshape(ex, (96, 64, 1)))
                except Exception as e:
                    logger.error(f"Error converting waveform to examples: {e}")
                    continue
                    
            # 如果沒有有效的例子，返回預設值
            if not tmp_all_examples:
                logger.warning("No valid examples extracted from audio segments")
                return [0], []
                
            tmp_all_examples = np.array(tmp_all_examples)
            all_examples.append(tmp_all_examples)
            
        # 如果沒有處理任何文件，返回預設值
        if not all_examples:
            logger.warning("No files processed")
            return [0], []
            
        # 預測
        result = []
        tmp_pred_result = []
        for patient in all_examples:
            patient_tmp_pred_result = []
            for seg in patient:
                co_1_predictions = model1.predict(seg.reshape(1,96,64,1), verbose=0)
                co_2_predictions = model2.predict(seg.reshape(1,96,64,1), verbose=0)
                ensemble_co_12 = co_1_predictions + co_2_predictions
                ensemble_co_12 = ensemble_co_12/2
                ensemble_co_12 = np.argmax(ensemble_co_12, axis=1)
                patient_tmp_pred_result.append(ensemble_co_12)
                
            if len(patient_tmp_pred_result) == 0:
                result.append(0)
            else:
                pred = sum(patient_tmp_pred_result)/len(patient_tmp_pred_result)
                if pred > 0.5:
                    result.append(1)
                else:
                    result.append(0)
                    
            tmp_pred_result.extend(patient_tmp_pred_result)
            
        return result, tmp_pred_result
        
    except Exception as e:
        logger.error(f"Error processing audio file: {e}")
        return [0], []  # 返回預設值，表示正常吞嚥

# Create model once outside the loop
model1 = create_model()
model2 = create_model()
model1.load_weights('best1_0.01_l27.h5', by_name=True)
model2.load_weights('best2_0.01_l27.h5', by_name=True)

# Test processing function with a sample file
# destination_file_name = './example/1761110940-03472cdc-5f6e-43c0-b2e4-cf0bfbc443d3-EStethoscopeAudio.wav'
# result, tmp_result = process_audio_file(destination_file_name)
# print(result, tmp_result)



# Main processing loop
logger.info("Starting AI model service")

while True:
    try:
        # Check database status
        ref = db.reference('/')
        test_var = ref.get()
        logger.info(f"Current database status: {test_var}")
        
        # 檢查是否有待處理的 AI 請求
        if isinstance(test_var, dict) and 'result' in test_var and test_var['result'] == 'waitingAI':
            logger.info("AI request detected, processing...")
            
            # 嘗試獲取文件名
            filename = None
            if 'filename' in test_var:
                filename = test_var['filename']
                logger.info(f"Found filename in database: {filename}")
            else:
                logger.warning("No filename found in database, using default")
                filename = "test0.wav"
            
            # File paths
            source_blob_name = f"file/{filename}"
            destination_file_name = "example/test1.wav"
            
            # Ensure directory exists
            os.makedirs(os.path.dirname(destination_file_name), exist_ok=True)
            
            try:
                # Download file from Firebase Storage
                logger.info(f"Attempting to download file: {source_blob_name}")
                blob = bucket.blob(source_blob_name)
                blob.download_to_filename(destination_file_name)
                logger.info(f"File downloaded to {destination_file_name}")
                
                # Process if file exists
                if os.path.isfile(destination_file_name):
                    # Process audio and get prediction
                    result, tmp_result = process_audio_file(destination_file_name)
                    
                    if result is not None:
                        logger.info(f"Prediction result: {result}")
                        # 更安全的寫法
                        logger.info(f"Tmp Prediction result: {[int(arr[0]) if len(arr) > 0 else None for arr in tmp_result]}")
                        # Update database with result
                        if result[0] == 0:
                            db.reference("/").update({"result": "0"})
                            logger.info("Database updated with result: 0")
                        else:
                            db.reference("/").update({"result": "1"})
                            logger.info("Database updated with result: 1")
                    else:
                        logger.error("Failed to get prediction result")
                        db.reference("/").update({"result": "error"})
                    
                    # Clean up downloaded file
                    if os.path.exists(destination_file_name):
                        os.remove(destination_file_name)
                        logger.info("Temporary file removed")
                else:
                    logger.error(f"Downloaded file not found: {destination_file_name}")
                    db.reference("/").update({"result": "error"})
            
            except Exception as e:
                logger.error(f"Error during file processing: {e}")
                db.reference("/").update({"result": "error"})
        
        # Add a delay to prevent high CPU usage
        time.sleep(2)
        
    except Exception as e:
        logger.error(f"Error in main loop: {e}")
        time.sleep(5)  # Longer delay on error