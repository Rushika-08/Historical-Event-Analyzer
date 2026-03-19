from flask import Flask, render_template, request, jsonify, send_from_directory
from flask_cors import CORS
import os
import time
import requests
import PyPDF2
import io
import json
from bs4 import BeautifulSoup
from werkzeug.utils import secure_filename
from datetime import datetime
import urllib3

# Disable SSL warnings (for testing)
urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

# Try to import AI modules (optional)
try:
    from modules.ai.ai_summarizer import AISummarizer
    from modules.ai.ai_qna import AIQnA
    from modules.ai.ai_timeline import AITimeline
    from modules.ai.ai_viewpoints import AIViewpoints
    AI_AVAILABLE = True
    print("✅ AI modules loaded successfully")
except ImportError as e:
    print(f"⚠️ AI modules not available: {e}")
    AI_AVAILABLE = False

app = Flask(__name__)
CORS(app)

# Configuration
app.config['SECRET_KEY'] = 'your-secret-key-here'
app.config['UPLOAD_FOLDER'] = 'static/uploads'
app.config['MAX_CONTENT_LENGTH'] = 50 * 1024 * 1024  # 50MB max file size
app.config['PROCESSING_TIMEOUT'] = 300  # 5 minutes

# Create necessary directories
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
os.makedirs('data/processed', exist_ok=True)
os.makedirs('vector_store', exist_ok=True)

# Store processing status
processing_status = {}

# ==================== ROUTES ====================

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/upload')
def upload_page():
    return render_template('upload.html')

@app.route('/analyze')
def analyze_page():
    return render_template('analyze.html')

@app.route('/qna')
def qna_page():
    return render_template('qna.html')

# ==================== STATIC FILES ====================

@app.route('/static/<path:filename>')
def serve_static(filename):
    return send_from_directory('static', filename)

# ==================== API TEST ====================

@app.route('/api/test')
def test_connection():
    """Test API connection"""
    return jsonify({
        'status': 'ok',
        'message': 'Server is running',
        'time': str(datetime.now()),
        'ai_available': AI_AVAILABLE,
        'upload_folder': app.config['UPLOAD_FOLDER'],
        'max_size': app.config['MAX_CONTENT_LENGTH']
    })

@app.route('/api/debug')
def debug_info():
    """Debug information"""
    routes = [str(rule) for rule in app.url_map.iter_rules()]
    return jsonify({
        'routes': routes,
        'upload_folder_exists': os.path.exists(app.config['UPLOAD_FOLDER']),
        'ai_available': AI_AVAILABLE,
        'python_version': os.sys.version
    })

# ==================== FILE UPLOAD ====================

@app.route('/api/upload', methods=['POST'])
def upload_document():
    """Handle file upload"""
    try:
        if 'file' not in request.files:
            return jsonify({'error': 'No file part'}), 400
        
        file = request.files['file']
        if file.filename == '':
            return jsonify({'error': 'No selected file'}), 400
        
        # Check file size
        file.seek(0, os.SEEK_END)
        file_length = file.tell()
        file.seek(0)
        
        if file_length > app.config['MAX_CONTENT_LENGTH']:
            return jsonify({'error': f'File too large. Max size is {app.config["MAX_CONTENT_LENGTH"]//(1024*1024)}MB'}), 400
        
        # Secure filename
        filename = secure_filename(file.filename)
        
        # Check file extension
        allowed_extensions = {'pdf', 'txt', 'docx', 'md', 'html'}
        ext = filename.rsplit('.', 1)[1].lower() if '.' in filename else ''
        if ext not in allowed_extensions:
            return jsonify({'error': f'File type .{ext} not allowed'}), 400
        
        # Generate job ID
        job_id = f"job_{int(time.time())}_{os.urandom(4).hex()}"
        
        # Save file
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)
        
        # Store initial status
        processing_status[job_id] = {
            'status': 'processing',
            'progress': 10,
            'message': 'File saved, starting analysis...',
            'filename': filename,
            'filepath': filepath,
            'start_time': time.time()
        }
        
        # Start background processing (simple version)
        def process_in_background():
            try:
                # Extract text based on file type
                processing_status[job_id]['progress'] = 30
                processing_status[job_id]['message'] = 'Extracting text...'
                
                text = extract_text_from_file(filepath, ext)
                
                processing_status[job_id]['progress'] = 60
                processing_status[job_id]['message'] = 'Generating summary...'
                
                # Generate summary
                summary = generate_summary(text)
                
                processing_status[job_id]['progress'] = 80
                processing_status[job_id]['message'] = 'Extracting key points...'
                
                # Extract key points
                key_points = extract_key_points(text)
                
                # Complete
                processing_status[job_id].update({
                    'status': 'completed',
                    'progress': 100,
                    'message': 'Analysis complete!',
                    'document_id': job_id,
                    'summary': summary,
                    'key_points': key_points[:5],
                    'text_length': len(text)
                })
                
            except Exception as e:
                processing_status[job_id].update({
                    'status': 'error',
                    'message': str(e),
                    'progress': 0
                })
        
        # Start background thread
        import threading
        thread = threading.Thread(target=process_in_background)
        thread.daemon = True
        thread.start()
        
        return jsonify({
            'success': True,
            'job_id': job_id,
            'filename': filename,
            'status': 'processing'
        })
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/upload-status/<job_id>')
def upload_status(job_id):
    """Get upload processing status"""
    status = processing_status.get(job_id, {
        'status': 'not_found',
        'progress': 0,
        'message': 'Job not found'
    })
    
    # Add estimated time if processing
    if status['status'] == 'processing' and 'start_time' in status:
        elapsed = time.time() - status['start_time']
        progress = status['progress']
        if progress > 0:
            total_estimate = (elapsed * 100) / progress
            remaining = max(0, total_estimate - elapsed)
            status['estimated_remaining'] = int(remaining)
    
    return jsonify(status)

# ==================== URL FETCH ====================

@app.route('/api/fetch-url', methods=['POST'])
def fetch_url():
    """Fetch and analyze content from URL"""
    try:
        data = request.json
        url = data.get('url', '').strip()
        topic = data.get('topic', '')
        
        if not url:
            return jsonify({'error': 'URL is required'}), 400
        
        print(f"🌐 Fetching URL: {url}")
        
        # Validate URL
        if not url.startswith(('http://', 'https://')):
            url = 'https://' + url
        
        # Fetch content
        headers = {
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36',
            'Accept': 'text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8',
            'Accept-Language': 'en-US,en;q=0.5',
            'Accept-Encoding': 'gzip, deflate',
            'Connection': 'keep-alive',
            'Upgrade-Insecure-Requests': '1'
        }
        
        response = requests.get(url, headers=headers, timeout=30, verify=False)
        response.raise_for_status()
        
        # Check content type
        content_type = response.headers.get('content-type', '').lower()
        
        if 'pdf' in content_type or url.lower().endswith('.pdf'):
            # Handle PDF
            text = extract_pdf_from_url(response.content)
            source_type = 'PDF'
        else:
            # Handle HTML
            soup = BeautifulSoup(response.text, 'html.parser')
            
            # Remove script and style elements
            for script in soup(['script', 'style', 'nav', 'footer', 'header']):
                script.decompose()
            
            # Get text
            text = soup.get_text()
            lines = (line.strip() for line in text.splitlines())
            chunks = (phrase.strip() for line in lines for phrase in line.split("  "))
            text = '\n'.join(chunk for chunk in chunks if chunk)
            source_type = 'HTML'
        
        if not text or len(text) < 100:
            return jsonify({'error': 'No readable content found at URL'}), 400
        
        # Generate document ID
        doc_id = f"url_{int(time.time())}"
        
        # Save content
        filename = secure_filename(url.split('/')[-1] or 'document.txt')
        if not filename.endswith('.txt'):
            filename += '.txt'
        
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        with open(filepath, 'w', encoding='utf-8') as f:
            f.write(text)
        
        # Generate summary and key points
        summary = generate_summary(text)
        key_points = extract_key_points(text)
        
        return jsonify({
            'success': True,
            'document_id': doc_id,
            'filename': filename,
            'source_url': url,
            'source_type': source_type,
            'topic': topic,
            'text_length': len(text),
            'summary': summary,
            'key_points': key_points[:5],
            'preview': text[:500] + '...' if len(text) > 500 else text
        })
        
    except requests.exceptions.RequestException as e:
        return jsonify({'error': f'Network error: {str(e)}'}), 500
    except Exception as e:
        return jsonify({'error': str(e)}), 500

# ==================== TEXT ANALYSIS ====================

@app.route('/api/analyze-text', methods=['POST'])
def analyze_text():
    """Analyze pasted text directly"""
    try:
        data = request.json
        text = data.get('text', '').strip()
        topic = data.get('topic', '')
        
        if not text:
            return jsonify({'error': 'Text is required'}), 400
        
        if len(text) < 50:
            return jsonify({'error': f'Text too short: {len(text)} characters (minimum 50)'}), 400
        
        print(f"📝 Analyzing text: {len(text)} characters, Topic: {topic}")
        
        # Generate document ID
        doc_id = f"text_{int(time.time())}"
        
        # Save text
        filename = f"text_analysis_{topic or 'document'}.txt"
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        with open(filepath, 'w', encoding='utf-8') as f:
            f.write(text)
        
        # Generate summary and key points
        summary = generate_summary(text)
        key_points = extract_key_points(text)
        
        return jsonify({
            'success': True,
            'document_id': doc_id,
            'filename': filename,
            'topic': topic,
            'text_length': len(text),
            'summary': summary,
            'key_points': key_points[:5],
            'preview': text[:300] + '...' if len(text) > 300 else text
        })
        
    except Exception as e:
        print(f"❌ Text analysis error: {e}")
        return jsonify({'error': str(e)}), 500

# ==================== HELPER FUNCTIONS ====================

def extract_text_from_file(filepath, ext):
    """Extract text from various file types"""
    try:
        if ext == 'pdf':
            return extract_pdf_text(filepath)
        elif ext == 'txt':
            with open(filepath, 'r', encoding='utf-8', errors='ignore') as f:
                return f.read()
        else:
            with open(filepath, 'r', encoding='utf-8', errors='ignore') as f:
                return f.read()
    except Exception as e:
        print(f"Text extraction error: {e}")
        return ""

def extract_pdf_text(filepath):
    """Extract text from PDF file"""
    text = []
    try:
        with open(filepath, 'rb') as file:
            pdf_reader = PyPDF2.PdfReader(file)
            # Read first 10 pages for speed
            max_pages = min(10, len(pdf_reader.pages))
            for i in range(max_pages):
                page = pdf_reader.pages[i]
                page_text = page.extract_text()
                if page_text:
                    text.append(page_text)
    except Exception as e:
        print(f"PDF extraction error: {e}")
    
    return '\n'.join(text)

def extract_pdf_from_url(pdf_content):
    """Extract text from PDF content"""
    text = []
    try:
        pdf_file = io.BytesIO(pdf_content)
        pdf_reader = PyPDF2.PdfReader(pdf_file)
        
        # Read first 10 pages for speed
        max_pages = min(10, len(pdf_reader.pages))
        for i in range(max_pages):
            page = pdf_reader.pages[i]
            page_text = page.extract_text()
            if page_text:
                text.append(page_text)
                
    except Exception as e:
        print(f"PDF extraction error: {e}")
    
    return '\n'.join(text)

def generate_summary(text):
    """Generate summary from text"""
    if AI_AVAILABLE:
        try:
            summarizer = AISummarizer()
            return summarizer.generate_summary(text)
        except:
            pass
    
    # Fallback simple summary
    sentences = text.split('. ')
    if len(sentences) <= 3:
        return text
    
    # Take first 2 and last 1 sentence
    summary_sentences = sentences[:2] + sentences[-1:]
    summary = '. '.join(summary_sentences) + '.'
    
    if len(summary) > 500:
        summary = summary[:500] + '...'
    
    return summary

def extract_key_points(text):
    """Extract key points from text"""
    if AI_AVAILABLE:
        try:
            summarizer = AISummarizer()
            return summarizer.extract_key_points(text)
        except:
            pass
    
    # Fallback simple extraction
    sentences = text.split('. ')
    points = []
    
    for sent in sentences[:8]:
        if len(sent) > 30 and len(sent) < 200:
            clean_sent = sent.strip()
            if clean_sent:
                points.append(clean_sent)
    
    return points

# ==================== MAIN ====================

if __name__ == '__main__':
    print("\n" + "="*60)
    print("🚀 Historical Event Analyzer Server")
    print("="*60)
    print(f"📁 Upload folder: {os.path.abspath(app.config['UPLOAD_FOLDER'])}")
    print(f"📊 Max file size: {app.config['MAX_CONTENT_LENGTH']//(1024*1024)}MB")
    print(f"🤖 AI Available: {AI_AVAILABLE}")
    print(f"🌐 Server URL: http://localhost:5000")
    print("="*60 + "\n")
    
    app.run(debug=True, host='0.0.0.0', port=5000)