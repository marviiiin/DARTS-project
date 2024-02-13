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
videoProcessProcess = None
streamCaptureProcess = None
# checkThread = None
videoProcessingParentPipe = None
videoProcessingChildPipe = None
streamParentPipe = None
streamChildPipe = None
startDetectionOperationFlag = False
stopDetectionOperationFlag = False
rtmp_url = "rtmp://131.247.15.242:8888/live/video01"
# rtmp_url = "rtmp://127.0.0.1:8888/live/video01"
youtube_url = None
video_direction = 'Omission'
shutdownEvent = Event()
# Statue variables for status of the detection program and each process
statusDict = {'detectionStatus': False, 'streamCaptureStatus': False, 'videoProcessingStatus': False, 'gpsFetchStatus': False}


# socketio setup
@socketio.on('connect')
def handle_connect(data):
    print('From app.py: Client connected')
    socketio.emit('updateStatus', statusDict)

@socketio.on('disconnect')
def handle_disconnect():
    print('From app.py: Client disconnected')


# Router set up
@app.route('/')
def index():
    return render_template('index.html', active_page='Detection')

# @app.route('/debuginfo')
# def debug_info():
#     return render_template('debugInfo.html', active_page='DebugInfo')

@app.route('/start-detection', methods=['POST'])
def start_detection():
    global streamCaptureProcess, videoProcessProcess, videoProcessingParentPipe, videoProcessingChildPipe, \
        streamParentPipe, streamChildPipe, video_direction, youtube_url, statusDict, startDetectionOperationFlag
    if(startDetectionOperationFlag):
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
    for myPipe in [videoProcessingParentPipe, videoProcessingChildPipe, streamParentPipe, streamChildPipe]:
        if (myPipe is not None) and (not myPipe.closed):
            myPipe.close()
        myPipe = None
    videoProcessingParentPipe, videoProcessingChildPipe = Pipe(True)
    streamParentPipe, streamChildPipe = Pipe(True)
    # streamCaptureProcess = Process(target=streamCaptureRTMP, args=(rtmp_url, rootFolder, streamChildPipe))
    streamCaptureProcess = Process(target=streamCaptureYouTube, args=(youtube_url, rootFolder, streamChildPipe, video_direction, outputFiles['streamCaptureOutput']))
    videoProcessProcess = Process(target = autoProcessing, args = (rootFolder, videoProcessingChildPipe, outputFiles['videoProcessingOutput'], outputFiles['detectionResults']))
    streamCaptureProcess.start()
    statusDict['streamCaptureStatus'] = True
    socketio.emit('mainOutput', {'message': 'Stream capture process started.'})
    videoProcessProcess.start()
    statusDict['videoProcessingStatus'] = True
    socketio.emit('mainOutput', {'message': 'Video processing process started.'})
    shutdownEvent.clear()
    # socketio.start_background_task(emitVideoProcessingResults, videoProcessingParentPipe, shutdownEvent)
    socketio.start_background_task(emitOutputFiles, outputFiles, shutdownEvent)
    statusDict['detectionStatus'] = True
    socketio.emit('updateStatus', statusDict)
    startDetectionOperationFlag = False
    # Process the data here or call other Python functions with these values
    return jsonify({'status': 'success', 'youtubeUrl': youtube_url, 'droneDirection': drone_direction})


@app.route('/stop-detection', methods=['POST'])
def stop_detection():
    global videoProcessingParentPipe, videoProcessingChildPipe, streamParentPipe, streamChildPipe, statusDict, stopDetectionOperationFlag
    if stopDetectionOperationFlag:
        return jsonify({'error': 'Operation in progress, please wait...'}), 429
    stopDetectionOperationFlag = True
    # STOP part code here
    if(videoProcessingParentPipe is not None):
        videoProcessingParentPipe.send("STOP")
        socketio.emit('mainOutput', {'message': 'Waiting for Video Processing process to stop.'})
    if(streamParentPipe is not None):
        streamParentPipe.send("STOP")
        socketio.emit('mainOutput', {'message': 'Waiting for Stream Capture process to stop.'})
    while (statusDict['videoProcessingStatus'] or statusDict['streamCaptureStatus']):
        # print("stop detection checking...")
        if(statusDict['videoProcessingStatus']):
            try:
                if(videoProcessingParentPipe.poll()):
                    msg = videoProcessingParentPipe.recv()
                    if(msg=="STOPED"):
                        socketio.emit('mainOutput', {'message': 'Video Processing process stoped.'})
                        videoProcessingParentPipe.close()
                        if((videoProcessingChildPipe is not None) and (not videoProcessingChildPipe.closed)):
                            videoProcessingChildPipe.close()
                        videoProcessingParentPipe = None
                        videoProcessingChildPipe = None
                        statusDict['videoProcessingStatus'] = False
            except Exception as err:
                print(f"Entoured an error: {err}")
                socketio.emit('mainOutput', {'message': 'Video Processing process stoped.'})
                if((videoProcessingChildPipe is not None) and (not videoProcessingChildPipe.closed)):
                    videoProcessingChildPipe.close()
                if((videoProcessingParentPipe is not None) and (not videoProcessingParentPipe.closed)):
                    videoProcessingParentPipe.close()
                videoProcessingChildPipe = None
                videoProcessingParentPipe = None
                statusDict['videoProcessingStatus'] = False

        if(statusDict['streamCaptureStatus']):
            try:
                if(streamParentPipe.poll()):
                    msg = streamParentPipe.recv()
                    if(msg=="STOPED"):
                        socketio.emit('mainOutput', {'message': 'Stream Capture process stoped.'})
                        streamParentPipe.close()
                        if ((streamChildPipe is not None) and (not streamChildPipe.closed)):
                            streamChildPipe.close()
                        streamParentPipe = None
                        streamChildPipe = None
                        statusDict['streamCaptureStatus'] = False
            except Exception as err:
                if((streamChildPipe is not None) and (not streamChildPipe.closed)):
                    streamChildPipe.close()
                if((streamParentPipe is not None) and (not streamParentPipe.closed)):
                    streamParentPipe.close()
                streamChildPipe = None
                streamParentPipe = None
                socketio.emit('mainOutput', {'message': 'Stream Capture process stoped.'})
                statusDict['streamCaptureStatus'] = False
        time.sleep(1)

    socketio.emit('mainOutput', {'message': 'All processes stoped.'})
    statusDict['detectionStatus'] = False
    shutdownEvent.set()
    socketio.emit('updateStatus', statusDict)
    stopDetectionOperationFlag = False
    return jsonify({'status': 'success'})


# Customized funtions
# show detection results based on Pipes.
# def emitVideoProcessingResults(parentPipe, shutdown_event):
#     while not shutdown_event.is_set():  # 检查事件是否被设置
#         socketio.emit('emitVideoProcessingResults', {'message': "Checking results..."})
#         try:
#             if(parentPipe.poll()):
#                 msg = parentPipe.recv()
#                 socketio.emit('detectionResults', {'message': msg})
#                 socketio.emit('emitVideoProcessingResults', {'message': f"Receiving result: {msg}"})
#         except Exception as err:
#             """ 当out_pipe接受不到输出的时候且输入被关闭的时候，会抛出EORFError，可以捕获并且退出子进程 """
#             print(f"Auto detection process is stoped because of {err}\n")
#             socketio.emit('emitVideoProcessingResults', {'message': f"Auto detection process is stoped because of {err}"})
#             if((parentPipe is not None) and (not parentPipe.closed)):
#                 parentPipe.close()
#                 parentPipe = None
#             break
#         time.sleep(3)

def emitOutputFiles(outputFiles, shutdown_event):
    while not shutdown_event.is_set():  # 检查事件是否被设置
        socketio.emit('emitOutputFiles', {'message': "Checking files..."})
        fileContent = None
        for key, value in outputFiles.items():
            # socketio.emit('emitOutputFiles', {'message': f"Checking file of {key}"})
            if(os.path.exists(value)):
                # print(f"{key} exists!\n")
                with open(value, 'r') as file:
                    # print(f"{key} reading!\n")
                    portalocker.lock(file, portalocker.LOCK_SH)
                    fileContent = file.read()
                    portalocker.unlock(file)
                socketio.emit(key, {'message': fileContent})
                    
        time.sleep(3)


if __name__ == '__main__':
    # app.run(debug=True, host='0.0.0.0', port=80)
    socketio.run(app, debug=True, host='0.0.0.0', port=80)


