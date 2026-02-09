from flask import Flask, request

app = Flask(__name__)

human_detected = False  # Global flag

@app.route('/human-alert', methods=['POST'])
def handle_alert():
    global human_detected
    human_detected = True
    print("⚠️ Human detected = TRUE")
    return "OK", 200

app.run(host='0.0.0.0', port=8080)