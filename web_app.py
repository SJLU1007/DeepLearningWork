# app.py - 完整修复版本
from flask import Flask, render_template_string, request, jsonify # type: ignore
import os
import pickle
import numpy as np # type: ignore
import librosa # type: ignore
from tensorflow.keras.models import load_model # type: ignore
from sklearn.metrics.pairwise import cosine_similarity # type: ignore
from collections import Counter
from tensorflow.keras.models import Model # type: ignore
import time

# 创建Flask应用
app = Flask(__name__)

# 禁用GPU避免CUDA错误
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'

# 加载模型和推荐库
print("正在加载模型...")
model = load_model(r"D:\deep learning\MUSICS\models\cnn_final_model.keras")
print("模型加载成功！")

genres = ['metal', 'disco', 'classical', 'hiphop', 'jazz', 'country', 'pop', 'blues', 'reggae', 'rock']

# 加载推荐库
print("正在加载推荐库...")
library_features = np.load(r"D:\deep learning\MUSICS\library_features.npy", allow_pickle=True)
with open(r"D:\deep learning\MUSICS\library_files.pkl", "rb") as f:
    library_files = pickle.load(f)
print(f"推荐库加载完成，共 {len(library_files)} 首歌曲")


def extract_song_features(audio_path, sr=22050, chunk=660000, hop_length=256):
    """提取歌曲的特征向量"""
    try:
        signal, _ = librosa.load(audio_path, sr=sr)
        if len(signal) < chunk:
            signal = np.pad(signal, (0, chunk - len(signal)))
        signal = signal[:chunk]
        
        xshape = signal.shape[0]
        window = 0.05
        overlap = 0.5
        chunk_size = int(xshape * window)
        offset = int(chunk_size * (1 - overlap))
        segments = [signal[i:i+chunk_size] for i in range(0, xshape - chunk_size + offset, offset)]
        segments = [s for s in segments if len(s) == chunk_size]
        
        if len(segments) == 0:
            return None
        
        specs = []
        for s in segments:
            mel = librosa.feature.melspectrogram(y=s, sr=sr, n_fft=1024, hop_length=hop_length, n_mels=128)
            specs.append(mel[:, :, np.newaxis])
        specs = np.array(specs)
        
        feature_extractor = Model(inputs=model.input, outputs=model.layers[-3].output)
        features = feature_extractor.predict(specs, verbose=0)
        song_feature = np.mean(features, axis=0)
        
        return song_feature
    except Exception as e:
        print(f"特征提取错误: {e}")
        return None


def predict_song(file_path):
    """预测音频文件的音乐流派"""
    try:
        signal, sr = librosa.load(file_path, duration=30)
        
        chunk = 33000
        offset = int(chunk * 0.5)
        signals = [signal[i:i+chunk] for i in range(0, len(signal) - chunk + offset, offset)]
        signals = [s for s in signals if len(s) == chunk]
        
        specs = []
        for s in signals:
            mel = librosa.feature.melspectrogram(y=s, n_fft=1024, hop_length=256, n_mels=128)
            specs.append(mel[:, :, np.newaxis])
        
        specs = np.array(specs)
        predictions = model.predict(specs, verbose=0)
        avg_pred = np.mean(predictions, axis=0)
        
        top_indices = np.argsort(avg_pred)[-3:][::-1]
        
        # 多数投票
        pred_labels = np.argmax(predictions, axis=1)
        final_label = Counter(pred_labels).most_common(1)[0][0]
        
        return {
            'main_genre': genres[top_indices[0]],
            'confidence': float(avg_pred[top_indices[0]]),
            'final_vote_genre': genres[final_label],
            'all_predictions': {genres[i]: float(avg_pred[i]) for i in range(len(genres))}
        }
    except Exception as e:
        print(f"预测错误: {e}")
        raise


# HTML模板
HTML_TEMPLATE = '''
<!DOCTYPE html>
<html>
<head>
    <title>音乐流派识别器</title>
    <style>
        body {
            font-family: Arial, sans-serif;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            margin: 0;
            padding: 20px;
            min-height: 100vh;
        }
        .container {
            max-width: 600px;
            margin: 0 auto;
            background: white;
            border-radius: 20px;
            padding: 30px;
            box-shadow: 0 20px 60px rgba(0,0,0,0.3);
        }
        h1 {
            text-align: center;
            color: #333;
        }
        .drop-area {
            border: 3px dashed #667eea;
            border-radius: 15px;
            padding: 40px;
            text-align: center;
            margin: 20px 0;
            cursor: pointer;
        }
        .drop-area:hover {
            background: #f0f0ff;
        }
        .file-input {
            display: none;
        }
        button {
            background: #667eea;
            color: white;
            border: none;
            padding: 12px 30px;
            border-radius: 8px;
            cursor: pointer;
            font-size: 16px;
            margin: 10px;
        }
        button:hover {
            background: #764ba2;
        }
        .result {
            margin-top: 20px;
            padding: 20px;
            border-radius: 10px;
            background: #f8f9fa;
            display: none;
        }
        .genre {
            font-size: 28px;
            font-weight: bold;
            text-align: center;
            padding: 15px;
            border-radius: 10px;
            margin: 10px 0;
        }
        .genre-metal { background: #2c3e50; color: white; }
        .genre-disco { background: #ff6b6b; color: white; }
        .genre-classical { background: #95e1d3; color: #333; }
        .genre-hiphop { background: #ffe66d; color: #333; }
        .genre-jazz { background: #f38181; color: white; }
        .genre-country { background: #d4a5a5; color: white; }
        .genre-pop { background: #ff9a8b; color: white; }
        .genre-blues { background: #aa96da; color: white; }
        .genre-reggae { background: #00b4d8; color: white; }
        .genre-rock { background: #4ecdc4; color: white; }
        .confidence {
            text-align: center;
            font-size: 16px;
            margin: 10px 0;
        }
        .recommend-list {
            list-style: none;
            padding: 0;
            margin: 15px 0;
        }
        .recommend-list li {
            background: #f0f0f0;
            padding: 8px 12px;
            margin: 5px 0;
            border-radius: 8px;
            font-size: 14px;
        }
        .loading {
            text-align: center;
            display: none;
        }
        .spinner {
            border: 4px solid #f3f3f3;
            border-top: 4px solid #667eea;
            border-radius: 50%;
            width: 40px;
            height: 40px;
            animation: spin 1s linear infinite;
            margin: 20px auto;
        }
        @keyframes spin {
            0% { transform: rotate(0deg); }
            100% { transform: rotate(360deg); }
        }
        .similarity {
            float: right;
            color: #667eea;
            font-size: 12px;
        }
    </style>
</head>
<body>
    <div class="container">
        <h1>🎵 音乐流派识别与推荐</h1>
        <div class="drop-area" onclick="document.getElementById('fileInput').click()">
            <p>🎶 点击选择音频文件</p>
        </div>
        <input type="file" id="fileInput" class="file-input" accept=".mp3,.wav,.flac">
        <div style="text-align: center">
            <button onclick="uploadFile()">开始识别</button>
        </div>
        <div class="loading" id="loading">
            <div class="spinner"></div>
            <p>分析中，请稍等...</p>
        </div>
        <div class="result" id="result"></div>
    </div>

    <script>
        let selectedFile = null;
        const fileInput = document.getElementById('fileInput');

        fileInput.addEventListener('change', (e) => {
            selectedFile = e.target.files[0];
            document.querySelector('.drop-area p').innerHTML = `📁 ${selectedFile.name}`;
        });

        async function uploadFile() {
            if (!selectedFile) {
                alert('请先选择音频文件');
                return;
            }

            const formData = new FormData();
            formData.append('file', selectedFile);

            document.getElementById('loading').style.display = 'block';
            document.getElementById('result').style.display = 'none';

            try {
                const response = await fetch('/predict', {
                    method: 'POST',
                    body: formData
                });
                const data = await response.json();
                if (data.error) {
                    alert('错误: ' + data.error);
                } else {
                    displayResult(data);
                }
            } catch (error) {
                alert('识别失败: ' + error);
            } finally {
                document.getElementById('loading').style.display = 'none';
            }
        }

        function displayResult(data) {
            const resultDiv = document.getElementById('result');
            const genreClass = data.main_genre.toLowerCase();
            
            let html = `
                <div class="genre ${genreClass}">
                    🎉 ${data.main_genre} 🎉
                </div>
                <div class="confidence">
                    置信度: ${(data.confidence * 100).toFixed(1)}%
                </div>
            `;
            
            // 显示推荐歌曲
            if (data.recommendations && data.recommendations.length > 0) {
                html += `<div style="margin-top: 15px;"><strong>🎧 相似歌曲推荐</strong></div>`;
                html += `<ul class="recommend-list">`;
                for (let rec of data.recommendations) {
                    html += `<li>🎵 ${rec.file_name} <span class="similarity">${(rec.similarity * 100).toFixed(1)}%</span></li>`;
                }
                html += `</ul>`;
            }
            
            resultDiv.innerHTML = html;
            resultDiv.style.display = 'block';
        }
    </script>
</body>
</html>
'''


@app.route('/')
def index():
    return render_template_string(HTML_TEMPLATE)


@app.route('/predict', methods=['POST'])
def predict():
    temp_path = None
    try:
        if 'file' not in request.files:
            return jsonify({'error': 'No file uploaded'}), 400
        
        file = request.files['file']
        if file.filename == '':
            return jsonify({'error': 'No file selected'}), 400
        
        # 获取当前工作目录，确保路径正确
        current_dir = os.path.dirname(os.path.abspath(__file__))
        temp_filename = f'temp_audio_{os.getpid()}_{int(time.time())}.{file.filename.split(".")[-1]}'
        temp_path = os.path.join(current_dir, temp_filename)
        
        print(f"保存临时文件到: {temp_path}")
        file.save(temp_path)
        
        # 验证文件是否成功保存
        if not os.path.exists(temp_path):
            print(f"文件保存失败: {temp_path}")
            return jsonify({'error': 'Failed to save file'}), 500
        
        print(f"文件保存成功，大小: {os.path.getsize(temp_path)} bytes")
        
        # 1. 预测流派
        result = predict_song(temp_path)
        
        # 2. 提取特征并推荐相似歌曲
        query_feature = extract_song_features(temp_path)
        if query_feature is not None:
            similarities = cosine_similarity(query_feature.reshape(1, -1), library_features)[0]
            sorted_indices = np.argsort(similarities)[::-1]
            
            recommendations = []
            for idx in sorted_indices:
                if len(recommendations) >= 3:  # 推荐3首
                    break
                # 确保推荐库中的文件存在
                if os.path.exists(library_files[idx]):
                    recommendations.append({
                        'file_name': os.path.basename(library_files[idx]),
                        'similarity': float(similarities[idx])
                    })
            result['recommendations'] = recommendations
        else:
            result['recommendations'] = []
        
        return jsonify(result)
    
    except Exception as e:
        print(f"预测过程中出错: {str(e)}")
        import traceback
        traceback.print_exc()
        return jsonify({'error': f'Prediction failed: {str(e)}'}), 500
    
    finally:
        # 确保清理临时文件
        if temp_path and os.path.exists(temp_path):
            try:
                os.remove(temp_path)
                print(f"临时文件已删除: {temp_path}")
            except Exception as e:
                print(f"删除临时文件失败: {e}")


if __name__ == '__main__':
    print("=" * 50)
    print("音乐流派识别与推荐系统启动")
    print("=" * 50)
    print("请在浏览器中打开: http://127.0.0.1:5000")
    print("=" * 50)
    app.run(debug=False, host='0.0.0.0', port=5000)