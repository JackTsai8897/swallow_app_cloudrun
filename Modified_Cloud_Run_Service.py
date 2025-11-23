import firebase_admin
from firebase_admin import db, credentials, storage
from google.cloud import storage as gcs
import os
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
from flask import Flask, request, jsonify
import soundfile as sf
import audioop
import math

# Configure logging
logging.basicConfig(
  level=logging.INFO,
  format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Flask app
app = Flask(__name__)

# Define a small constant to avoid log(0)
_EPSILON = 1e-10
TARGET_SAMPLE_RATE = 4000

# Global variables for models
model1 = None
model2 = None
firebase_initialized = False
bucket = None

def download_models_from_gcs():
  """從 Google Cloud Storage 下載模型文件"""
  try:
      client = gcs.Client()
      bucket_name = os.getenv('MODEL_BUCKET', 'project-dysphagia.appspot.com')
      
      # 創建模型目錄
      model_dir = "/app/models"
      os.makedirs(model_dir, exist_ok=True)
      
      # 下載模型文件
      model_files = [
          "best1_0.01_l27.h5",
          "best2_0.01_l27.h5"
      ]
      
      for model_file in model_files:
          local_path = os.path.join(model_dir, model_file)
          
          # 檢查文件是否已存在
          if os.path.exists(local_path):
              logger.info(f"{model_file} already exists, skipping download")
              continue
          
          try:
              blob = client.bucket(bucket_name).blob(f"models/{model_file}")
              logger.info(f"Downloading {model_file} from GCS...")
              blob.download_to_filename(local_path)
              logger.info(f"Downloaded {model_file} successfully")
          except Exception as e:
              logger.error(f"Failed to download {model_file}: {e}")
              return None
      
      return model_dir
      
  except Exception as e:
      logger.error(f"Error downloading models from GCS: {e}")
      return None

def create_model():
  """創建 VGGish 模型架構"""
  logger.info("Creating model architecture...")
  vggish_model = Sequential()
  
  vggish_model.add(Conv2D(64, (3, 3), activation='relu', padding='same', name='conv1', 
                         input_shape=(vggish_params.NUM_FRAMES, vggish_params.NUM_BANDS, 1), trainable=True))
  vggish_model.add(MaxPooling2D(padding='same', name='pool1'))
  vggish_model.add(Conv2D(128, (3, 3), activation='relu', padding='same', name='conv2', trainable=True))
  vggish_model.add(MaxPooling2D(padding='same', name='pool2'))
  vggish_model.add(Conv2D(256, (3, 3), activation='relu', padding='same', name='conv3/conv3_1', trainable=True))
  vggish_model.add(Conv2D(256, (3, 3), activation='relu', padding='same', name='conv3/conv3_2', trainable=True))
  vggish_model.add(MaxPooling2D(padding='same', name='pool3'))
  vggish_model.add(Conv2D(512, (3, 3), activation='relu', padding='same', name='conv4/conv4_1', trainable=True))
  vggish_model.add(Conv2D(512, (3, 3), activation='relu', padding='same', name='conv4/conv4_2', trainable=True))
  vggish_model.add(MaxPooling2D(padding='same', name='pool4'))
  vggish_model.add(Flatten(name='flatten_'))
  vggish_model.add(Dense(4096, activation='relu', name='fc1/fc1_1'))
  vggish_model.add(Dropout(0.5))
  vggish_model.add(Dense(512, activation='relu', name='fc1/fc1_2'))
  vggish_model.add(Dropout(0.25))
  vggish_model.add(Dense(2, activation='softmax', name='fc2'))
  
  return vggish_model

def initialize_models():
  """初始化並載入模型"""
  global model1, model2
  
  try:
      # 下載模型文件
      model_dir = download_models_from_gcs()
      if not model_dir:
          raise Exception("Failed to download models from GCS")
      
      # 創建模型
      model1 = create_model()
      model2 = create_model()
      
      # 載入權重
      model1_path = os.path.join(model_dir, "best1_0.01_l27.h5")
      model2_path = os.path.join(model_dir, "best2_0.01_l27.h5")
      
      if not os.path.exists(model1_path) or not os.path.exists(model2_path):
          raise Exception("Model files not found after download")
      
      logger.info("Loading model weights...")
      model1.load_weights(model1_path, by_name=True)
      model2.load_weights(model2_path, by_name=True)
      
      logger.info("Models initialized successfully")
      return True
      
  except Exception as e:
      logger.error(f"Error initializing models: {e}")
      return False

def init_firebase():
    """初始化 Firebase"""
    global firebase_initialized, bucket
    
    try:
        # 嘗試從 Cloud Storage 下載憑證
        cred_file_path = '/tmp/firebase-credentials.json'
        
        if os.getenv('GOOGLE_APPLICATION_CREDENTIALS'):
            # 如果環境變數已設定，直接使用
            cred = credentials.ApplicationDefault()
        else:
            # 嘗試從 Cloud Storage 下載憑證
            try:
                client = gcs.Client()
                bucket_name = os.getenv('MODEL_BUCKET', 'project-dysphagia.appspot.com')
                
                logger.info("Downloading Firebase credentials from Cloud Storage...")
                blob = client.bucket(bucket_name).blob('credentials/project-dysphagia-firebase-adminsdk-1ae27-232b1529af.json')
                blob.download_to_filename(cred_file_path)
                logger.info("Firebase credentials downloaded successfully")
                
                # 使用下載的憑證
                cred = credentials.Certificate(cred_file_path)
            except Exception as e:
                logger.warning(f"Failed to download Firebase credentials: {e}")
                logger.warning("Falling back to default credentials")
                cred = credentials.ApplicationDefault()
        
        firebase_admin.initialize_app(cred, {
            'storageBucket': 'project-dysphagia.appspot.com',
            'databaseURL': 'https://project-dysphagia-default-rtdb.firebaseio.com'
        })
        
        bucket = storage.bucket()
        firebase_initialized = True
        
        # 清理臨時憑證檔案
        if os.path.exists(cred_file_path):
            os.remove(cred_file_path)
            
        logger.info("Firebase initialized successfully")
        return True
        
    except Exception as e:
        logger.error(f"Firebase initialization error: {e}")
        return False

def calculate_energy_single_channel(data, sample_width):
  """計算音頻能量"""
  energy_sqrt = max(audioop.rms(data, sample_width), _EPSILON)
  return 20 * math.log10(energy_sqrt)

def sound_event_detect_dB(audio_path, threshold=1.6, stop=0.9):
  """音頻事件檢測"""
  y, sr = librosa.load(audio_path, sr=None, mono=True)
  frame_length = 1024
  hop_length = 512
  y_bytes = (y * 32767).astype(np.int16).tobytes()
  sample_width = 2
  
  energy = []
  for i in range(0, len(y_bytes) - frame_length * sample_width, hop_length * sample_width):
      frame = y_bytes[i:i + frame_length * sample_width]
      energy.append(calculate_energy_single_channel(frame, sample_width))

  energy = np.array(energy)
  threshold = np.mean(energy) + threshold * np.std(energy)
  times = librosa.frames_to_time(np.arange(len(energy)), sr=sr, hop_length=hop_length)
  
  sound_events = energy > threshold
  count = 1
  temp = 0
  time_events = []
  for i, event in enumerate(sound_events):
      if event and i>0 and sound_events[i-1]!=True:
          if times[i]-times[temp] > stop:
              time_events.append(times[i])
              count += 1
              temp = i
  return time_events

def process_audio_file(file_path):
  """處理音頻文件並進行預測"""
  try:
      all_examples = []
      for f in glob.glob(file_path):
          if not os.path.exists(f) or os.path.getsize(f) == 0:
              logger.error(f"File {f} does not exist or is empty")
              return None, None
              
          try:
              data, sr = sf.read(f, dtype='float32')
              if len(data) == 0:
                  logger.error(f"Audio file {f} contains no data")
                  return None, None
                  
              if sr > TARGET_SAMPLE_RATE:
                  logger.info(f"Resampling audio from {sr}Hz to {TARGET_SAMPLE_RATE}Hz")
                  data = librosa.resample(data, orig_sr=sr, target_sr=TARGET_SAMPLE_RATE)
                  sr = TARGET_SAMPLE_RATE
                  logger.info(f"Resampling completed. New sample rate: {sr}Hz")
              
          except Exception as e:
              logger.error(f"Failed to read audio file {f}: {e}")
              return None, None
              
          time_events = sound_event_detect_dB(f)
          
          if not time_events:
              logger.warning(f"No sound events detected in file {f}")
              return [0], []
              
          segments = []
          for i in time_events:
              second = int(sr*i)
              if second + sr <= len(data):
                  segments.append(data[second:second+sr])
              
          if not segments:
              logger.warning("No valid audio segments found")
              return [0], []
              
          tmp_all_examples = []
          for seg in segments:
              try:
                  ex = vggish_input.waveform_to_examples(seg, sr)
                  if ex.size > 0:
                      tmp_all_examples.append(np.reshape(ex, (96, 64, 1)))
              except Exception as e:
                  logger.error(f"Error converting waveform to examples: {e}")
                  continue
                  
          if not tmp_all_examples:
              logger.warning("No valid examples extracted from audio segments")
              return [0], []
              
          tmp_all_examples = np.array(tmp_all_examples)
          all_examples.append(tmp_all_examples)
          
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
      return [0], []

# Flask 路由
@app.route('/health', methods=['GET'])
def health_check():
  """健康檢查端點"""
  return jsonify({
      "status": "healthy", 
      "firebase": firebase_initialized,
      "models_loaded": model1 is not None and model2 is not None
  })

@app.route('/predict', methods=['POST'])
def predict():
  """預測端點 - 由 Cloud Function 調用"""
  try:
      if not firebase_initialized:
          return jsonify({"error": "Firebase not initialized"}), 500
          
      if model1 is None or model2 is None:
          return jsonify({"error": "Models not loaded"}), 500
      
      data = request.json
      filename = data.get('filename')
      record_id = data.get('record_id')  # 新增記錄 ID
      
      if not filename:
          return jsonify({"error": "filename is required"}), 400
      
      logger.info(f"Processing prediction for file: {filename}, record_id: {record_id}")
      
      # 下載並處理文件
      source_blob_name = f"file/{filename}"
      destination_file_name = f"/tmp/{filename}"
      
      try:
          blob = bucket.blob(source_blob_name)
          blob.download_to_filename(destination_file_name)
          
          result, tmp_result = process_audio_file(destination_file_name)
          
          # 清理臨時文件
          if os.path.exists(destination_file_name):
              os.remove(destination_file_name)
          
          prediction_result = result[0] if result else 0
          details = [int(arr[0]) if len(arr) > 0 else None for arr in tmp_result] if tmp_result else []
          
          logger.info(f"Prediction completed for {filename}: {prediction_result}")
          
          # 如果有 record_id，直接更新 Firebase
          if record_id:
              try:
                  db.reference(f"/{record_id}").update({
                      "result": str(prediction_result),
                      "processed_at": datetime.now().isoformat(),
                      "status": "completed"
                  })
                  logger.info(f"Updated Firebase record {record_id} with result: {prediction_result}")
              except Exception as e:
                  logger.error(f"Failed to update Firebase: {e}")
          
          return jsonify({
              "result": prediction_result,
              "details": details,
              "record_id": record_id,
              "status": "success"
          })
          
      except Exception as e:
          logger.error(f"Error processing file {filename}: {e}")
          
          # 更新錯誤狀態到 Firebase
          if record_id:
              try:
                  db.reference(f"/{record_id}").update({
                      "result": "error",
                      "error_message": str(e),
                      "processed_at": datetime.now().isoformat(),
                      "status": "error"
                  })
              except Exception as update_error:
                  logger.error(f"Failed to update error status to Firebase: {update_error}")
          
          return jsonify({"error": str(e), "record_id": record_id}), 500
      
  except Exception as e:
      logger.error(f"Prediction error: {e}")
      return jsonify({"error": str(e)}), 500

if __name__ == '__main__':
  logger.info("Starting Dysphagia AI Service...")
  
  # 初始化 Firebase
  firebase_initialized = init_firebase()
  
  # 初始化模型
  models_loaded = initialize_models()
  
  if not models_loaded:
      logger.error("Failed to load models, exiting...")
      exit(1)
  
  # 啟動 Flask 應用
  port = int(os.environ.get('PORT', 8080))
  logger.info(f"Starting Flask app on port {port}")
  app.run(host='0.0.0.0', port=port, debug=False)