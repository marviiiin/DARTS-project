import os, sys
import time
import shutil
from datetime import datetime
import subprocess
from multiprocessing import Process, Pipe, Queue
from PyQt5.QtWidgets import QMainWindow,QApplication,QWidget,QMessageBox
from PyQt5 import QtWidgets
from PyQt5.QtCore import Qt, QThread, pyqtSignal
from Ui_mainWindow import Ui_MainWindow  #导入你写的界面类
import qdarkstyle
from qdarkstyle.light.palette import LightPalette
from bailiAPLib import autoProcessing
import streamlink
import av

class MyMainWindow(QMainWindow,Ui_MainWindow): #这里也要记得改

    rootFolder = "C:/yoloV4/thermal_90_degrees_phase1/darknet/test_videos/Test/videos/realtimeProcessing/"
    # watchFolder = rootFolder + 'watchFolder/'
    videoProcessProcess = None
    streamCaptureProcess = None
    checkThread = None
    parentPipe = None
    childPipe = None
    streamParentPipe = None
    streamChildPipe = None
    rtmp_url = "rtmp://131.247.15.242:8888/live/video01"
    # rtmp_url = "rtmp://127.0.0.1:8888/live/video01"
    # youtube_url = 'https://www.youtube.com/watch?v=Wfce__7p2F8&ab_channel=BaiLi'
    youtube_url = 'https://youtu.be/y8FFP3bSrWc'
    video_direction = None

    def __init__(self,parent =None):
        super(MyMainWindow,self).__init__(parent)
        self.setupUi(self)
        # self.pushButton_Browser.clicked.connect(self.choose_folder)
        self.pushButton_Start.clicked.connect(self.start_processing)
        self.pushButton_Stop.clicked.connect(self.stop_processing)
        self.pushButton_CheckRes.clicked.connect(self.check_res)
        self.pushButton_Stop.setEnabled(False)  # 将按钮设置为不可点击
        
    
    # def choose_folder(self):
    #     directory=QtWidgets.QFileDialog.getExistingDirectory(None,"Choose Folder","C:/yoloV4/thermal_90_degrees_phase1/darknet/test_videos/Test/videos/baili/")
    #     self.watchFolder = directory
    #     self.lineEdit_ShowFolderPath.setText(self.watchFolder)
    
    def start_processing(self):
        # if(len(self.watchFolder)==0):
        #     msg_box = QMessageBox(QMessageBox.Warning, 'Warning', 'Please choose a watch folder!')
        #     msg_box.exec_()
        # else:
        # checkFlag = True
        if(self.comboBox.currentText()=="From left to right"):
            self.video_direction = "left"
        else:
            self.video_direction = "right"
        self.youtube_url = 'https://youtu.be/' + self.lineEdit.text()
        self.textBrowser_ShowRes.clear()
        self.parentPipe, self.childPipe = Pipe(True)
        self.streamParentPipe, self.streamChildPipe = Pipe(True)
        # self.streamCaptureProcess = Process(target=streamCaptureRTMP, args=(self.rtmp_url, self.rootFolder, self.streamChildPipe))
        self.streamCaptureProcess = Process(target=streamCaptureYouTube, args=(self.youtube_url, self.rootFolder, self.streamChildPipe, self.video_direction))
        self.videoProcessProcess = Process(target = autoProcessing, args = (self.rootFolder,self.childPipe))
        self.videoProcessProcess.start()
        self.streamCaptureProcess.start()
        # self.videoProcess.join()
        # self.checkThread = CheckProcessedFolder(self.rootFolder, self.parentPipe)  # 创建一个线程
        self.checkThread = CheckProcessedFolder(self.parentPipe)  # 创建一个线程
        self.checkThread._sum.connect(self.update_res)  # 线程发过来的信号挂接到槽函数update_sum
        self.checkThread.start()  # 线程启动
        self.pushButton_Start.setEnabled(False)  # 将按钮设置为不可点击
        self.pushButton_Stop.setEnabled(True)
        self.pushButton_CheckRes.setEnabled(False)  # 将按钮设置为不可点击
            
    def stop_processing(self):
        # if(self.videoProcess is None):
        #     msg_box = QMessageBox(QMessageBox.Warning, 'Warning', 'Please start to process first!')
        #     msg_box.exec_()
        # else:
        self.checkThread.stop()
        self.parentPipe.send("STOP")
        self.parentPipe.close()
        self.streamParentPipe.send("STOP")
        self.streamParentPipe.close()
        # if(os.path.exists(self.watchFolder + "\\detailedRes\\perRunning\\tempRes.txt")):
        #     TIMESTAMP = "{0:%Y-%m-%dT%H-%M-%S}".format(datetime.now())
        #     shutil.move(self.watchFolder + "\\detailedRes\\perRunning\\tempRes.txt", self.watchFolder + "\\detailedRes\\perRunning\\" + TIMESTAMP + "-SavedRes.txt")
        self.textBrowser_ShowRes.clear()
        self.pushButton_Start.setEnabled(True)
        self.pushButton_Stop.setEnabled(False)
        self.pushButton_CheckRes.setEnabled(True)  # 将按钮设置为不可点击

    def check_res(self):
        fileInfo=QtWidgets.QFileDialog.getOpenFileName(None,"Choose File","C:/yoloV4/thermal_90_degrees_phase1/darknet/test_videos/Test/videos/realtimeProcessing/resultsFolder/", "txt files(*.txt)")
        # print(fileInfo)
        if(len(fileInfo[0])>=1):
            fileName = fileInfo[0]
            with open(fileName, 'r') as sourceFile:
                fileContent = sourceFile.read()
            self.textBrowser_ShowRes.setText(fileContent)
        # if(not (os.path.exists(self.watchFolder + "\\detailedRes"))):
        #     msg_box = QMessageBox(QMessageBox.Warning, 'Warning', 'Please start to process first!')
        #     msg_box.exec_()
        # else:
        #     os.startfile(self.watchFolder + "\\detailedRes")
    
    def update_res(self, contents):
        # self.textBrowser_ShowRes.setText(contents)
        self.textBrowser_ShowRes.insertPlainText(contents)
        self.textBrowser_ShowRes.moveCursor(self.textBrowser_ShowRes.textCursor().End)  #文本框显示到底部
        if not ("No" in contents):
            msg_box = QMessageBox(QMessageBox.Warning, 'Warning', contents)
            msg_box.exec_()

        # readFile = self.rootFolder + "\\resultsFolder\\perRunning\\tempRes.txt"
        # with open(readFile, 'r') as sourceFile:
        #     lines = sourceFile.readlines()  # 读取所有行
        #     # first_line = lines[0]  # 取第一行
        #     last_line = lines[-1]  # 取最后一行
        #     if not ("No" in last_line):
        #         msg_box = QMessageBox(QMessageBox.Warning, 'Warning', last_line)
        #         msg_box.exec_()
    
    # def record_stream(self, rtmp_url, output_folder, segment_length=120):
    #     # 生成文件名中的时间戳
    #     timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    #     output_template = os.path.join(output_folder, f"live_segment_{timestamp}_%03d.mp4")
    #     # 构建 ffmpeg 命令
    #     command = [
    #         'ffmpeg', '-rw_timeout', '5000000', '-i', rtmp_url, '-c', 'copy', '-map', '0', '-segment_time', 
    #         str(segment_length), '-f', 'segment', '-reset_timestamps', '1', output_template
    #     ]
    #     subprocess.run(command)

def streamCaptureRTMP(rtmp_url, rootFolder, childPipe, segment_length=120):
    # 检测直播是否在进行的逻辑在这里可能需要更复杂的方法
    # 以下是一个简单的循环，需要根据实际情况调整
    streamFlag = True
    while streamFlag:
        try:
            print("Checking live stream...")
            # 尝试记录流，如果直播没有进行，ffmpeg命令会失败
            # self.record_stream(self.rtmp_url, self.streamOutputFolder)
            # 生成文件名中的时间戳
            timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
            output_template = os.path.join(rootFolder+'streamingFolder/', f"live_segment_{timestamp}_%03d.mp4")
            moveTOTemplate = os.path.join(rootFolder+'watchFolder/', f"live_segment_{timestamp}_%03d.mp4")
            # 构建 ffmpeg 命令
            command = [
                'ffmpeg', '-rw_timeout', '5000000', '-i', rtmp_url, '-c', 'copy', '-map', '0', '-segment_time', 
                str(segment_length), '-f', 'segment', '-reset_timestamps', '1', output_template
            ]
            # subprocess.run(command)
            # 捕获 stderr
            subprocess.run(command, stderr=subprocess.PIPE, text=True, check=True)
        except subprocess.CalledProcessError as e:
            # print("Live stream not active. Retrying in 3 seconds.")
            print(f"Error occurred: {e.stderr}. Retrying in 3 seconds.")
            time.sleep(3)
        else:
            shutil.move(output_template, moveTOTemplate)

        # try:
        #     shutil.move(output_template, moveTOTemplate)
        # except Exception:
        #     print("Error in move files...")
            
        print("Streaming process listening...")
        if(childPipe.poll()):
            try:
                msg = childPipe.recv()
                if(msg=="STOP"):
                    print("Streaming process stops!")
                    streamFlag = False
                    childPipe.close()
                    break
            except EOFError:
                """ 当out_pipe接受不到输出的时候且输入被关闭的时候，会抛出EORFError，可以捕获并且退出子进程 """
                streamFlag = False
                childPipe.close()
                break

def streamCaptureYouTube(youtube_url, rootFolder, childPipe, video_direction, segment_duration=120, retry_interval=5):
    streamFlag = True
    output_folder = rootFolder+'streamingFolder/'
    watch_folder = rootFolder+'watchFolder/'
    os.makedirs(output_folder, exist_ok=True)
    os.makedirs(watch_folder, exist_ok=True)

    while streamFlag:
        try:
            print('Parsing live broadcast url...')
            streams = streamlink.streams(youtube_url)
            if 'best' not in streams:
                raise Exception('No suitable stream found.')

            live_stream_url = streams['best'].url
            container = av.open(live_stream_url)

            while True:
                print('Recording live broadcast...')
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                segment_path = output_folder + video_direction + f"-{timestamp}.mp4"
                # segment_path = os.path.join(output_folder, f"segment_{timestamp}.mp4")
                output = av.open(segment_path, mode='w', format='mp4')
                stream = output.add_stream(template=container.streams.video[0])

                # # Set resolution and frame rate
                # # 获取原始视频流
                # input_stream = container.streams.video[0]

                # # 创建一个新的视频流
                # stream = output.add_stream(template=input_stream)

                # # 设置新的视频流参数
                # stream.width = 640
                # stream.height = 512
                # stream.pix_fmt = 'yuv420p'  # 设置像素格式
                # # stream.codec_context.time_base = av.Rational(1, 25)  # 设置帧率的基准
                # # stream.codec_context.framerate = av.Rational(25, 1)  # 设置帧率
                # # 直接设置帧率和时间基准
                # stream.codec_context.framerate = 25  # 设置帧率为 25fps

                start_time = None
                end_time = time.time() + segment_duration
                try:
                    for packet in container.demux():
                        if time.time() > end_time:
                            break
                        if packet.stream.type == 'video':
                            if start_time is None:
                                start_time = packet.dts
                            packet.dts -= start_time
                            packet.pts -= start_time
                            packet.stream = stream
                            output.mux(packet)
                            # print("Streaming process listening...")
                            try:
                                if(childPipe.poll()):
                                    msg = childPipe.recv()
                                    if(msg=="STOP"):
                                        print("Streaming process stops!")
                                        streamFlag = False
                                        childPipe.close()
                                        break
                            except (OSError, BrokenPipeError, EOFError):
                                """ 当out_pipe接受不到输出的时候且输入被关闭的时候，会抛出EORFError，可以捕获并且退出子进程 """
                                print("Streaming process stops!")
                                streamFlag = False
                                childPipe.close()
                                break
                except KeyboardInterrupt:
                    print("Interrupted by user. Exiting...")
                    break
                finally:
                    output.close()
                    shutil.move(segment_path, watch_folder)
                    print('Finished one video clip recording!')
                    print("Streaming process listening...")
                    try:
                        if(childPipe.poll()):
                            msg = childPipe.recv()
                            if(msg=="STOP"):
                                print("Streaming process stops!")
                                streamFlag = False
                                childPipe.close()
                                break
                    except (OSError, BrokenPipeError, EOFError):
                        """ 当out_pipe接受不到输出的时候且输入被关闭的时候，会抛出EORFError，可以捕获并且退出子进程 """
                        print("Streaming process stops!")
                        streamFlag = False
                        childPipe.close()
                        break
        
        except KeyboardInterrupt:
            print("Interrupted by user. Exiting...")
            break
        except Exception as e:
            print(f"Error: {e}. Reconnecting in {retry_interval} seconds...")
            time.sleep(retry_interval)
        finally:
            print("Streaming process listening...")
            try:
                if(childPipe.poll()):
                    msg = childPipe.recv()
                    if(msg=="STOP"):
                        print("Streaming process stops!")
                        streamFlag = False
                        childPipe.close()
                        break
            except (OSError, BrokenPipeError, EOFError):
                """ 当out_pipe接受不到输出的时候且输入被关闭的时候，会抛出EORFError，可以捕获并且退出子进程 """
                print("Streaming process stops!")
                streamFlag = False
                childPipe.close()
                break

    

class CheckProcessedFolder(QThread):
    _sum = pyqtSignal(str)  # 信号类型 str
    # rootFolder = ""
    checkFlag = True
    # saveFileName = ''

    def __init__(self, parentPipe):
        super().__init__()
        self.parentPipe = parentPipe
        self.checkFlag = True
        # # Used to write to file, now implemented in the autoProcessing code
        # self.rootFolder = rootFolder
        # timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        # self.saveFileName = self.rootFolder + "resultsFolder/" + timestamp + '_results.txt'
 
    def run(self):
        # processedFolder = self.watchFolder + "\\ProcessedVideos"
        # readFile = self.watchFolder + "\\detailedRes\\perRunning\\tempRes.txt"
        # videoNum = 0
        while(self.checkFlag):
            print("Checking thread...")
            
            try:
                if(self.parentPipe.poll()):
                    msg = self.parentPipe.recv()
                    self._sum.emit(msg)
                    # # Used to write to file, now implemented in the autoProcessing code
                    # with open(self.saveFileName, 'a') as saveFileWriter:
                    #     saveFileWriter.write(msg)
            except (OSError, BrokenPipeError, EOFError):
                """ 当out_pipe接受不到输出的时候且输入被关闭的时候，会抛出EORFError，可以捕获并且退出子进程 """
                print("Checking thread stops!")
                self.checkFlag = False
                self.parentPipe.close()
                break
            time.sleep(3)


        #     if((os.path.exists(processedFolder)) and (os.path.exists(readFile))):
        #         videoFiles = os.listdir(processedFolder)
        #         if('.DS_Store' in videoFiles):
        #             videoFiles.remove('.DS_Store')
        #         videoFiles = [x for x in videoFiles if(('.mp4' in x) or ('.MP4' in x))]
        #         if((len(videoFiles)>videoNum) and (os.access(readFile, os.R_OK))):
        #             videoNum = len(videoFiles)
        #             with open(readFile, 'r') as sourceFile:
        #                 fileContent = sourceFile.read()
        #             self._sum.emit(fileContent)  # 计算结果完成后，发送结果
        #             time.sleep(3)
        #     time.sleep(3)
        # print("Checking thread is going to stop!\n")

    def stop(self):
        print("Checking thread stops!")
        self.checkFlag = False




if __name__ == "__main__":
    app = QApplication(sys.argv)
    myWin = MyMainWindow()
    # setup stylesheet
    # app.setStyleSheet(qdarkstyle.load_stylesheet_pyqt5())
    app.setStyleSheet(qdarkstyle.load_stylesheet(qt_api='pyqt5', palette=LightPalette()))
    myWin.show()
    sys.exit(app.exec_())    