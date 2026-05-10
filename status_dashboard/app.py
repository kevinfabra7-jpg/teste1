import os
import subprocess
import json
from datetime import datetime
from flask import Flask, render_template, jsonify

app = Flask(__name__)

def get_git_status():
    try:
        branch = subprocess.check_output(['git', 'rev-parse', '--abbrev-ref', 'HEAD'], cwd=os.getcwd()).decode().strip()
        status = subprocess.check_output(['git', 'status', '--short'], cwd=os.getcwd()).decode().strip()
        return {'branch': branch, 'status': status}
    except Exception:
        return {'branch': 'N/A', 'status': 'N/A'}

def get_process_info():
    # simple count of python processes in this project directory
    try:
        result = subprocess.check_output(['tasklist', '/FI', 'IMAGENAME eq python.exe'], shell=True).decode()
        lines = result.strip().split('\n')
        count = len([l for l in lines if 'python.exe' in l])
        return {'python_processes': count}
    except Exception:
        return {'python_processes': 0}

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/status')
def status():
    data = {
        'timestamp': datetime.now().isoformat(),
        'git': get_git_status(),
        'processes': get_process_info(),
        'files': len([f for f in os.listdir('.') if os.path.isfile(f)])
    }
    return jsonify(data)

if __name__ == '__main__':
    # Run in development mode with hot reload
    app.run(debug=True, host='127.0.0.1', port=5000)
