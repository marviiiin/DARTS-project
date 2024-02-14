from flask import Flask, render_template, request, jsonify
from flask_bootstrap import Bootstrap
from flask_socketio import SocketIO, join_room
import time
import subprocess
from multiprocessing import Process, Pipe, Event
import portalocker
from bailiAPLibWeb import autoProcessing
from streamCaptureYouTube import streamCaptureYouTube
import os, sys
import threading
from datetime import datetime

app = Flask(__name__)
bootstrap=Bootstrap(app)
# app.config['SECRET_KEY'] = 'secret!'
socketio = SocketIO(app)


# Variables set up
rootFolder = "C:/yoloV4/thermal_90_degrees_phase1/darknet/test_videos/Test/videos/realtimeProcessing/"
experimentFolder = None
subFolders = ['.cacheFiles/', 'logsFolder/', 'processedFolder/', 'streamingFolder/', 'watchFolder/']
outputFiles = {}
outputFilesName = ['streamCaptureOutput', 'videoProcessingOutput', 'detectionResults', 'gpsFetchOutput']
videoProcessProcess = None
streamCaptureProcess = None
# checkThread = None
videoProcessingParentPipe = None
videoProcessingChildPipe = None
startDetectionOperationFlag = False
stopDetectionOperationFlag = False
rtmp_url = "rtmp://131.247.15.242:8888/live/video01"
# rtmp_url = "rtmp://127.0.0.1:8888/live/video01"
youtube_url = None
video_direction = 'Omission'
shutdownEvent = Event()
threadShutdwonEvent = threading.Event()
# Statue variables for status of the detection program and each process
statusDict = {'detectionStatus': False, 'streamCaptureStatus': False, 'videoProcessingStatus': False, 'gpsFetchStatus': False}


# socketio setup
@socketio.on('connect')
def handle_connect():
    print('From app.py: Client connected')
    # socketio.emit('updateStatus', statusDict)

@socketio.on('join')
def on_join(data):
    room = data['room']
    join_room(room)
    if(room=='detection'):
        socketio.emit('updateStatus', statusDict, room=room)
    elif(room=='logs'):
        # print(outputFiles)
        if outputFiles:
            for key, value in outputFiles.items():
                # socketio.emit('emitOutputFiles', {'message': f"Checking file of {key}"}, room='logs')
                # print(key, value)
                if(os.path.exists(value) and (not key=='detectionResults')):
                    # print(f"{key} exists!\n")
                    with open(value, 'r') as file:
                        # print(f"{key} reading!\n")
                        portalocker.lock(file, portalocker.LOCK_SH)
                        fileContent = file.read()
                        portalocker.unlock(file)
                    socketio.emit(key, {'message': fileContent}, room=room)

@socketio.on('disconnect')
def handle_disconnect():
    print('From app.py: Client disconnected')


# Router set up
@app.route('/')
def detection():
    return render_template('detection.html', active_page='detection')

@app.route('/logs')
def logs():
    return render_template('logs.html', active_page='logs')

@app.route('/history')
def history():
    return render_template('history.html', active_page='history')

@app.route('/start-detection', methods=['POST'])
def start_detection():
    global streamCaptureProcess, videoProcessProcess, videoProcessingParentPipe, videoProcessingChildPipe, \
        video_direction, youtube_url, statusDict, startDetectionOperationFlag, experimentFolder, outputFiles
    if(startDetectionOperationFlag or statusDict['detectionStatus']):
        return jsonify({'error': 'Operation in progress, please wait...'}), 429
    startDetectionOperationFlag = True
    socketio.emit('clear', {})
    data = request.json
    print(data)
    youtube_url = data['youtubeUrl']
    drone_direction = data['droneDirection']
    highwayName = data['highwayName']
    if(drone_direction=="From left to right"):
        video_direction = "left"
    elif(drone_direction=="From right to left"):
        video_direction = "right"
    else:
        video_direction = drone_direction
    youtube_url = 'https://youtu.be/' + youtube_url
    # Read current datetime and create corresponding folders
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    experimentFolder = rootFolder + highwayName + '/' + timestamp + '/'
    os.makedirs(experimentFolder, exist_ok=True)
    # Make sure each folder exists
    for eachFolder in subFolders:
        if(not os.path.exists(experimentFolder+eachFolder)):
            os.makedirs(experimentFolder+eachFolder, exist_ok=True)
    # Update outputFolder
    for eachName in outputFilesName:
        outputFiles[eachName] = experimentFolder + 'logsFolder/' + eachName + '.txt'
    # Make sure each pipe has been closed
    for myPipe in [videoProcessingParentPipe, videoProcessingChildPipe]:
        if (myPipe is not None) and (not myPipe.closed):
            myPipe.close()
        myPipe = None
    shutdownEvent.clear()
    threadShutdwonEvent.clear()
    videoProcessingParentPipe, videoProcessingChildPipe = Pipe(True)
    # streamCaptureProcess = Process(target=streamCaptureRTMP, args=(rtmp_url, rootFolder, streamChildPipe))
    streamCaptureProcess = Process(target=streamCaptureYouTube, args=(youtube_url, experimentFolder, video_direction, shutdownEvent, outputFiles['streamCaptureOutput']))
    videoProcessProcess = Process(target = autoProcessing, args = (experimentFolder, videoProcessingChildPipe, shutdownEvent, outputFiles['videoProcessingOutput'], outputFiles['detectionResults']))
    streamCaptureProcess.start()
    statusDict['streamCaptureStatus'] = True
    socketio.emit('mainOutput', {'message': 'Stream capture process started.'}, room='logs')
    videoProcessProcess.start()
    statusDict['videoProcessingStatus'] = True
    socketio.emit('mainOutput', {'message': 'Video processing process started.'}, room='logs')
    # socketio.start_background_task(emitVideoProcessingResults, videoProcessingParentPipe, threadShutdwonEvent)
    socketio.start_background_task(emitOutputFiles, outputFiles, threadShutdwonEvent)
    statusDict['detectionStatus'] = True
    socketio.emit('updateStatus', statusDict, room="detection")
    startDetectionOperationFlag = False
    # Process the data here or call other Python functions with these values
    return jsonify({'status': 'success', 'youtubeUrl': youtube_url, 'droneDirection': drone_direction}), 200


@app.route('/stop-detection', methods=['POST'])
def stop_detection():
    global videoProcessingParentPipe, videoProcessingChildPipe, statusDict, stopDetectionOperationFlag
    if (stopDetectionOperationFlag):
        return jsonify({'error': 'Operation in progress, please wait...'}), 429
    if(not statusDict['detectionStatus']):
        return jsonify({'error': 'Detection has not been strated, please start it first...'}), 429
    stopDetectionOperationFlag = True
    shutdownEvent.set()
    # STOP part code here
    if(videoProcessProcess is not None):
        socketio.emit('mainOutput', {'message': 'Waiting for Video Processing process to stop.'}, room='logs')
    else:
        statusDict['videoProcessingStatus'] = False
        socketio.emit('updateStatus', statusDict, room='detection')
    if(streamCaptureProcess is not None):
        socketio.emit('mainOutput', {'message': 'Waiting for Stream Capture process to stop.'}, room='logs')
    else:
        statusDict['streamCaptureStatus'] = False
        socketio.emit('updateStatus', statusDict, room='detection')
    while (statusDict['videoProcessingStatus'] or statusDict['streamCaptureStatus']):
        # print("stop detection checking...")
        if(statusDict['videoProcessingStatus'] and (not videoProcessProcess.is_alive())):
            socketio.emit('mainOutput', {'message': 'Video Processing process stoped.'}, room='logs')
            statusDict['videoProcessingStatus'] = False
            socketio.emit('updateStatus', statusDict, room='detection')
        if(statusDict['streamCaptureStatus'] and (not streamCaptureProcess.is_alive())):
            socketio.emit('mainOutput', {'message': 'Stream Capture process stoped.'}, room='logs')
            statusDict['streamCaptureStatus'] = False
            socketio.emit('updateStatus', statusDict, room='detection')

        time.sleep(1)

    socketio.emit('mainOutput', {'message': 'All processes stoped.'}, room='logs')
    statusDict['detectionStatus'] = False
    threadShutdwonEvent.set()
    socketio.emit('updateStatus', statusDict, room='detection')
    stopDetectionOperationFlag = False
    return jsonify({'status': 'success'}), 200

@app.route('/get-highway-list', methods=['GET'])
def get_list_a():
    # 返回列表A的数据，示例为静态列表
    highwayFolders = [d for d in os.listdir(rootFolder) if os.path.isdir(os.path.join(rootFolder, d))]
    return jsonify(highwayFolders)

@app.route('/get-datetime-list', methods=['POST'])
def get_list_b():
    data = request.get_json()
    selectedItem = data['selectedItem']
    highwayFolder = rootFolder + selectedItem + '/'
    datetimeFolders = [d for d in os.listdir(highwayFolder) if os.path.isdir(os.path.join(highwayFolder, d))]
    # 根据selectedItem查询并返回列表B的数据，示例为静态列表
    return jsonify(datetimeFolders)

@app.route('/get-detection-result', methods=['POST'])
def get_final_result():
    data = request.get_json()
    fileContent = None
    selectedItem = data['selectedItem']
    # print(selectedItem)
    resultsFile = rootFolder + selectedItem + 'logsFolder/detectionResults.txt'
    if(os.path.exists(resultsFile)):
        with open(resultsFile, 'r') as file:
            # print(f"{key} reading!\n")
            portalocker.lock(file, portalocker.LOCK_SH)
            fileContent = file.read()
            portalocker.unlock(file)
        return jsonify({'results': fileContent}), 200
    else:
        return jsonify({'error': 'No detection results file found under this option'}), 404
    # 根据selectedItem查询并返回最终结果，示例为静态文本
    

# Customized funtions
# # show detection results based on Pipes.
# def emitVideoProcessingResults(parentPipe, threadShutdwonEvent):
#     while not threadShutdwonEvent.is_set():  # 检查事件是否被设置
#         socketio.emit('emitVideoProcessingResults', {'message': "Checking results..."}, room='logs')
#         try:
#             if(parentPipe.poll()):
#                 msg = parentPipe.recv()
#                 socketio.emit('detectionResults', {'message': msg}, room='detection')
#                 socketio.emit('emitVideoProcessingResults', {'message': f"Receiving result: {msg}"}, room='logs')
#         except Exception as err:
#             """ 当out_pipe接受不到输出的时候且输入被关闭的时候，会抛出EORFError，可以捕获并且退出子进程 """
#             print(f"Auto detection process is stoped because of {err}\n")
#             socketio.emit('emitVideoProcessingResults', {'message': f"Auto detection process is stoped because of {err}"})
#             if((parentPipe is not None) and (not parentPipe.closed)):
#                 parentPipe.close()
#                 parentPipe = None
#             break
#         time.sleep(3)
#     socketio.emit('mainOutput', {'message': 'emitVideoProcessingResults thread stopped!'}, room='logs')

def emitOutputFiles(outputFiles, threadShutdwonEvent):
    while not threadShutdwonEvent.is_set():  # 检查事件是否被设置
        socketio.emit('emitOutputFiles', {'message': "Checking files..."}, room='logs')
        fileContent = None
        for key, value in outputFiles.items():
            # socketio.emit('emitOutputFiles', {'message': f"Checking file of {key}"}, room='logs')
            if(os.path.exists(value)):
                # print(f"{key} exists!\n")
                with open(value, 'r') as file:
                    # print(f"{key} reading!\n")
                    portalocker.lock(file, portalocker.LOCK_SH)
                    fileContent = file.read()
                    portalocker.unlock(file)
                if(key=='detectionResults'):
                    socketio.emit(key, {'message': fileContent}, room='detection')
                else:
                    socketio.emit(key, {'message': fileContent}, room='logs')
                    
        time.sleep(3)
    socketio.emit('mainOutput', {'message': 'emitOutputFiles thread stopped!'}, room='logs')




if __name__ == '__main__':
    # app.run(debug=True, host='0.0.0.0', port=80)
    socketio.run(app, debug=True, host='0.0.0.0', port=80)


