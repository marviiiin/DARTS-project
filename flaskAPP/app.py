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

app = Flask(__name__)
bootstrap=Bootstrap(app)
# app.config['SECRET_KEY'] = 'secret!'
socketio = SocketIO(app)


# Variables set up
rootFolder = "C:/yoloV4/thermal_90_degrees_phase1/darknet/test_videos/Test/videos/realtimeProcessing/"
subFolders = ['.cacheFiles/', 'outputsFolder/', 'processedFolder/', 'resultsFolder/', 'streamingFolder/', 'watchFolder/']
outputFiles = {'streamCaptureOutput': rootFolder+'outputsFolder/streamCaptureOutput.txt',
               'videoProcessingOutput': rootFolder+'outputsFolder/videoProcessingOutput.txt',
               'detectionResults': rootFolder+'outputsFolder/detectionResultsOutput.txt',
               'gpsFetchOutput': rootFolder+'outputsFolder/gpsFetchOutput.txt'}
detectionResFiles = {'detectionResults': rootFolder+'outputsFolder/detectionResultsOutput.txt'}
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
    if(data['room']=='detection'):
        socketio.emit('updateStatus', statusDict, room=room)
    elif(data['room']=='logs'):
        for key, value in outputFiles.items():
            # socketio.emit('emitOutputFiles', {'message': f"Checking file of {key}"}, room='logs')
            if(os.path.exists(value)):
                # print(f"{key} exists!\n")
                with open(value, 'r') as file:
                    # print(f"{key} reading!\n")
                    portalocker.lock(file, portalocker.LOCK_SH)
                    fileContent = file.read()
                    portalocker.unlock(file)
                if(not key=='detectionResults'):
                    socketio.emit(key, {'message': fileContent}, room='logs')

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
        video_direction, youtube_url, statusDict, startDetectionOperationFlag
    if(startDetectionOperationFlag or statusDict['detectionStatus']):
        return jsonify({'error': 'Operation in progress, please wait...'}), 429
    startDetectionOperationFlag = True
    socketio.emit('clear', {})
    data = request.json
    print(data)
    youtube_url = data['youtubeUrl']
    drone_direction = data['droneDirection']
    if(drone_direction=="From left to right"):
        video_direction = "left"
    elif(drone_direction=="From right to left"):
        video_direction = "right"
    else:
        video_direction = drone_direction
    youtube_url = 'https://youtu.be/' + youtube_url
    # Make sure each folder exists
    for eachFolder in subFolders:
        if(not os.path.exists(rootFolder+eachFolder)):
            os.makedirs(rootFolder+eachFolder, exist_ok=True)
    # Make sure each pipe has been closed
    for myPipe in [videoProcessingParentPipe, videoProcessingChildPipe]:
        if (myPipe is not None) and (not myPipe.closed):
            myPipe.close()
        myPipe = None
    shutdownEvent.clear()
    threadShutdwonEvent.clear()
    videoProcessingParentPipe, videoProcessingChildPipe = Pipe(True)
    # streamCaptureProcess = Process(target=streamCaptureRTMP, args=(rtmp_url, rootFolder, streamChildPipe))
    streamCaptureProcess = Process(target=streamCaptureYouTube, args=(youtube_url, rootFolder, video_direction, shutdownEvent, outputFiles['streamCaptureOutput']))
    videoProcessProcess = Process(target = autoProcessing, args = (rootFolder, videoProcessingChildPipe, shutdownEvent, outputFiles['videoProcessingOutput'], outputFiles['detectionResults']))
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


