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
from datetime import datetime, timedelta
import pandas as pd
from zoneinfo import ZoneInfo
import math

app = Flask(__name__)
bootstrap=Bootstrap(app)
# app.config['SECRET_KEY'] = 'secret!'
socketio = SocketIO(app)


# Variables set up
rootFolder = "C:/yoloV4/thermal_90_degrees_phase1/darknet/test_videos/Test/videos/realtimeProcessing/"
experimentFolder = None
subFolders = ['.cacheFiles/', 'recordsFolder/', 'processedFolder/', 'streamingFolder/', 'watchFolder/']
outputFiles = {}
outputFilesName = ['streamCaptureLogs', 'videoProcessingLogs', 'gpsFetchResults', 'detectionResultsLogs']
detectionResultsFile = None

processHandler = {'stream': None, 'video': None}
# videoProcessingParentPipe = None
# videoProcessingChildPipe = None
youtube_url = None
video_direction = None
rtmp_url = "rtmp://131.247.15.242:8888/live/video01"
# rtmp_url = "rtmp://127.0.0.1:8888/live/video01"
detectionOperationFlags = {'start': False, 'stop': False, 'pause': False}
# Statue variables for status of the detection program and each process
statusDict = {'detectionStatus': False, 'streamCaptureStatus': False, 'videoProcessingStatus': False, 'gpsFetchStatus': False}

shutdownEvents = {'stream': Event(), 'video': Event(), 'thread': threading.Event()}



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

@app.route('/gps-upload', methods=['POST'])
def receive_gps_data():
    if (not shutdownEvents['video'].is_set() and outputFiles):
        data = request.data
        if (data.isascii() and (len(data.decode('utf-8').split(','))>=3)):  # 简单校验，确保接收到的是纯文本数据
            with open(outputFiles['gpsFetchResults'], 'a') as file:
                portalocker.lock(file, portalocker.LOCK_EX)
                file.write(data.decode('utf-8') + '\n')
                portalocker.unlock(file)
            return 'Data received\n', 200
        else:
            return 'Invalid data format\n', 400

@app.route('/start-detection', methods=['POST'])
def start_detection():
    global processHandler, statusDict, youtube_url, video_direction, \
        detectionOperationFlags, experimentFolder, outputFiles, detectionResultsFile
    if(detectionOperationFlags['start'] or detectionOperationFlags['stop'] or detectionOperationFlags['pause']):
        return jsonify({'error': 'Operation in progress, please wait...'}), 429
    if(statusDict['detectionStatus']):
        return jsonify({'error': 'Detection has not been stopped, please stop it first...'}), 429
    detectionOperationFlags['start'] = True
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
        outputFiles[eachName] = experimentFolder + 'recordsFolder/' + eachName + '.txt'
    detectionResultsFile = experimentFolder + 'detectionResults.txt'
    for key, value in shutdownEvents.items():
        value.clear()
    # streamCaptureProcess = Process(target=streamCaptureRTMP, args=(rtmp_url, rootFolder, streamChildPipe))
    processHandler['stream'] = Process(target=streamCaptureYouTube, args=(youtube_url, experimentFolder, video_direction, shutdownEvents['stream'], outputFiles['streamCaptureLogs']))
    processHandler['video'] = Process(target = autoProcessing, args = (experimentFolder, shutdownEvents['video'], outputFiles['videoProcessingLogs'], outputFiles['detectionResultsLogs']))
    processHandler['stream'].start()
    statusDict['streamCaptureStatus'] = True
    statusDict['gpsFetchStatus'] = True
    socketio.emit('mainOutput', {'message': 'Stream capture process started.'}, room='logs')
    processHandler['video'].start()
    statusDict['videoProcessingStatus'] = True
    socketio.emit('mainOutput', {'message': 'Video processing process started.'}, room='logs')
    # socketio.start_background_task(emitVideoProcessingResults, videoProcessingParentPipe, threadShutdwonEvent)
    socketio.start_background_task(emitOutputFiles, outputFiles, shutdownEvents['thread'])
    statusDict['detectionStatus'] = True
    socketio.emit('updateStatus', statusDict, room="detection")
    detectionOperationFlags['start'] = False
    # Process the data here or call other Python functions with these values
    return jsonify({'status': 'success', 'youtubeUrl': youtube_url, 'droneDirection': drone_direction}), 200


@app.route('/stop-detection', methods=['POST'])
def stop_detection():
    global statusDict, detectionOperationFlags
    if (detectionOperationFlags['start'] or detectionOperationFlags['stop'] or detectionOperationFlags['pause']):
        return jsonify({'error': 'Operation in progress, please wait...'}), 429
    if(not statusDict['detectionStatus']):
        return jsonify({'error': 'Detection has not been strated, please start it first...'}), 429
    detectionOperationFlags['stop'] = True
    shutdownEvents['stream'].set()
    shutdownEvents['video'].set()
    # STOP part code here
    if(processHandler['video'] is not None):
        socketio.emit('mainOutput', {'message': 'Waiting for Video Processing process to stop.'}, room='logs')
    else:
        statusDict['videoProcessingStatus'] = False
        socketio.emit('updateStatus', statusDict, room='detection')
    if(processHandler['stream'] is not None):
        socketio.emit('mainOutput', {'message': 'Waiting for Stream Capture & GPS fetch process to stop.'}, room='logs')
    else:
        statusDict['streamCaptureStatus'] = False
        socketio.emit('updateStatus', statusDict, room='detection')
    while (statusDict['videoProcessingStatus'] or statusDict['streamCaptureStatus']):
        # print("stop detection checking...")
        if(statusDict['videoProcessingStatus'] and (not processHandler['video'].is_alive())):
            socketio.emit('mainOutput', {'message': 'Video Processing process stoped.'}, room='logs')
            statusDict['videoProcessingStatus'] = False
            socketio.emit('updateStatus', statusDict, room='detection')
        if(statusDict['streamCaptureStatus'] and (not processHandler['stream'].is_alive())):
            socketio.emit('mainOutput', {'message': 'Stream Capture & GPS fetch process stoped.'}, room='logs')
            statusDict['streamCaptureStatus'] = False
            statusDict['gpsFetchStatus'] = False
            socketio.emit('updateStatus', statusDict, room='detection')

        time.sleep(1)

    socketio.emit('mainOutput', {'message': 'All processes stoped.'}, room='logs')
    statusDict['detectionStatus'] = False
    shutdownEvents['thread'].set()
    socketio.emit('updateStatus', statusDict, room='detection')
    detectionOperationFlags['stop'] = False
    return jsonify({'status': 'success'}), 200

@app.route('/toggle-state', methods=['POST'])
def toggle_state():
    global processHandler, detectionOperationFlags, statusDict
    if (detectionOperationFlags['start'] or detectionOperationFlags['stop'] or detectionOperationFlags['pause']):
        return jsonify({'error': 'Operation in progress, please wait...'}), 429
    if(not statusDict['detectionStatus']):
        return jsonify({'error': 'Detection has not been strated, please start it first...'}), 429
    detectionOperationFlags['pause'] = True
    current_state = request.json.get('current_state')
    if current_state == 'Pause Detection':
        # 在这里添加代码来暂停你的程序
        new_state = 'Resume Detection'
        shutdownEvents['stream'].set()
        while (statusDict['streamCaptureStatus']):
            if(not processHandler['stream'].is_alive()):
                socketio.emit('mainOutput', {'message': 'Stream Capture & GPS fetch process paused.'}, room='logs')
                statusDict['streamCaptureStatus'] = False
                statusDict['gpsFetchStatus'] = False
                socketio.emit('updateStatus', statusDict, room='detection')
            time.sleep(1)
    elif(current_state == 'Resume Detection'):
        # 在这里添加代码来恢复你的程序
        new_state = 'Pause Detection'
        shutdownEvents['stream'].clear()
        processHandler['stream'] = Process(target=streamCaptureYouTube, args=(youtube_url, experimentFolder, video_direction, shutdownEvents['stream'], outputFiles['streamCaptureLogs']))
        processHandler['stream'].start()
        socketio.emit('mainOutput', {'message': 'Stream Capture & GPS fetch process started from pausing.'}, room='logs')
        statusDict['streamCaptureStatus'] = True
        statusDict['gpsFetchStatus'] = True
        socketio.emit('updateStatus', statusDict, room='detection')
    else:
        new_state = 'Pause Detection'
    detectionOperationFlags['pause'] = False
    return jsonify(new_state=new_state), 200

@app.route('/restart-server', methods=['POST'])
def restart():
    print("Restarting the Flask app...")
    for key, value in processHandler.items():
        if(value is not None):
            value.terminate()
            value.join()
    os._exit(0)  # 让Flask应用退出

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
    resultsFile = rootFolder + selectedItem + 'detectionResults.txt'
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
    time.sleep(5)   # Wait to let every process starts first
    while not threadShutdwonEvent.is_set():  # 检查事件是否被设置
        socketio.emit('emitOutputFiles', {'message': "Checking files..."}, room='logs')
        fileContent = None
        for key, value in outputFiles.items():
            if(os.path.exists(value)):
                with open(value, 'r') as file:
                    portalocker.lock(file, portalocker.LOCK_SH)
                    fileContent = file.read()
                    portalocker.unlock(file)
                if(key=='detectionResultsLogs'):
                    detectionResultsFileContent = None
                    with open(detectionResultsFile, 'r') as file:
                        portalocker.lock(file, portalocker.LOCK_SH)
                        detectionResultsFileContent = file.read()
                        portalocker.unlock(file)
                    detectionResultsFileLines = detectionResultsFileContent.split('\n')
                    # Begin to process and combine the GPS coordinates
                    fileLines = fileContent.split('\n')
                    if((len(detectionResultsFileLines) < len(fileLines))):
                        if (not os.path.exists(outputFiles['gpsFetchResults'])):
                            break
                        # 从B中删除所有包含A中所有字符串的元素
                        filteredFileLines = [item for item in fileLines if not all(substring in item for substring in detectionResultsFileLines)]
                        # New result came, need to generate new detectionResults.txt file
                        # just append new results to the .ext file
                        # The format of the detectionResultsLogs.txt file is: videoFileName(videoDirection-datetime,(No Incident.) or (Incident Detected!)\n)
                        # Read the GPS coordinates file, the format of the file is: datetime,latitude,longitude\n
                        gpsDf = pd.read_csv(outputFiles['gpsFetchResults'], header=None, names=['datetime', 'latitude', 'longitude'])
                        # 将'datetime'列的字符串转换为datetime对象，这里指定了自定义的格式
                        gpsDf['datetime'] = pd.to_datetime(gpsDf['datetime'], format='%Y%m%d_%H%M%S')
                        # 首先将时间本地化为UTC（如果原始时间代表的是UTC时间），然后转换到"America/New_York"时区
                        gpsDf['datetime'] = gpsDf['datetime'].dt.tz_localize(ZoneInfo("UTC")).dt.tz_convert(ZoneInfo("America/New_York"))
                        # 确保'latitude'和'longitude'列为float64类型
                        gpsDf['latitude'] = gpsDf['latitude'].astype('float64')
                        gpsDf['longitude'] = gpsDf['longitude'].astype('float64')
                        for i in range(0, len(filteredFileLines)):
                            datetimeIdx = datetime.strptime(filteredFileLines[i].split(',')[0].split('-')[0], "%Y%m%d_%H%M%S")
                            # 创建时间区间
                            start_time = datetimeIdx
                            end_time = datetimeIdx + timedelta(seconds=math.ceil(float(filteredFileLines[i].split(',')[1])))
                            # 过滤df以获取datetime列在指定时间区间内的记录
                            filtered_df = gpsDf[(gpsDf['datetime'] >= start_time) & (gpsDf['datetime'] <= end_time)]
                            # 计算过滤后的记录的latitude和longitude的平均值
                            latitude_mean = filtered_df['latitude'].mean()
                            longitude_mean = filtered_df['longitude'].mean()
                            # 检查平均值是否为NaN
                            if ((not pd.isna(latitude_mean)) and (not pd.isna(longitude_mean))):
                                # splicing results
                                resStr = filteredFileLines[i] + ',' + str(latitude_mean) + ',' + str(longitude_mean)
                                with open(detectionResultsFile, 'a') as file:
                                    portalocker.lock(file, portalocker.LOCK_EX)
                                    file.write(resStr + '\n')
                                    portalocker.unlock(file)
                        # Read file content of detectionResultsFile and emit
                        with open(detectionResultsFile, 'a') as file:
                            portalocker.lock(file, portalocker.LOCK_SH)
                            fileContent = file.read()
                            portalocker.unlock(file)
                        socketio.emit('detectionResults', {'message': fileContent}, room='detection')
                else:
                    socketio.emit(key, {'message': fileContent}, room='logs')
                    
        time.sleep(3)
    socketio.emit('mainOutput', {'message': 'emitOutputFiles thread stopped!'}, room='logs')




if __name__ == '__main__':
    # app.run(debug=True, host='0.0.0.0', port=80)
    socketio.run(app, debug=True, host='0.0.0.0', port=80)


