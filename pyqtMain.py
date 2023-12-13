import os, sys
import time
import shutil
from datetime import datetime
from multiprocessing import Process, Pipe
from PyQt5.QtWidgets import QMainWindow,QApplication,QWidget,QMessageBox
from PyQt5 import QtWidgets
from PyQt5.QtCore import Qt, QThread, pyqtSignal
from Ui_mainWindow import Ui_MainWindow  #导入你写的界面类
import qdarkstyle
from qdarkstyle.light.palette import LightPalette
from bailiAPLib import autoProcessing

class MyMainWindow(QMainWindow,Ui_MainWindow): #这里也要记得改

    watchFolder = ""
    videoProcess = None
    out_pipe = None
    in_pipe = None

    def __init__(self,parent =None):
        super(MyMainWindow,self).__init__(parent)
        self.setupUi(self)
        self.pushButton_Browser.clicked.connect(self.choose_folder)
        self.pushButton_Start.clicked.connect(self.start_processing)
        self.pushButton_Stop.clicked.connect(self.stop_processing)
        self.pushButton_CheckRes.clicked.connect(self.check_res)
    
    def choose_folder(self):
        directory=QtWidgets.QFileDialog.getExistingDirectory(None,"Choose Folder","C:/yoloV4/thermal_90_degrees_phase1/darknet/test_videos/Test/videos/baili/")
        self.watchFolder = directory
        self.lineEdit_ShowFolderPath.setText(self.watchFolder)
    
    def start_processing(self):
        if(len(self.watchFolder)==0):
            msg_box = QMessageBox(QMessageBox.Warning, 'Warning', 'Please choose a watch folder!')
            msg_box.exec_()
        else:
            # checkFlag = True
            self.out_pipe, self.in_pipe = Pipe(True)
            self.videoProcess = Process(target = autoProcessing, args = (self.watchFolder,(self.out_pipe, self.in_pipe)))
            self.videoProcess.start()
            # self.videoProcess.join()
            self.in_pipe.close()
            self.checkThread = CheckProcessedFolder(self.watchFolder)  # 创建一个线程
            self.checkThread._sum.connect(self.update_res)  # 线程发过来的信号挂接到槽函数update_sum
            self.checkThread.start()  # 线程启动
            self.pushButton_Start.setEnabled(False)  # 将按钮设置为不可点击
            
    def stop_processing(self):
        if(self.videoProcess is None):
            msg_box = QMessageBox(QMessageBox.Warning, 'Warning', 'Please start to process first!')
            msg_box.exec_()
        else:
            self.out_pipe.send("STOP")
            self.out_pipe.close()
            self.checkThread.stop()
            if(os.path.exists(self.watchFolder + "\\detailedRes\\perRunning\\tempRes.txt")):
                TIMESTAMP = "{0:%Y-%m-%dT%H-%M-%S}".format(datetime.now())
                shutil.move(self.watchFolder + "\\detailedRes\\perRunning\\tempRes.txt", self.watchFolder + "\\detailedRes\\perRunning\\" + TIMESTAMP + "-SavedRes.txt")
            self.textBrowser_ShowRes.clear()
            self.pushButton_Start.setEnabled(True)

    def check_res(self):
        if(not (os.path.exists(self.watchFolder + "\\detailedRes"))):
            msg_box = QMessageBox(QMessageBox.Warning, 'Warning', 'Please start to process first!')
            msg_box.exec_()
        else:
            os.startfile(self.watchFolder + "\\detailedRes")
    
    def update_res(self, contents):
        self.textBrowser_ShowRes.setText(contents)
        self.textBrowser_ShowRes.moveCursor(self.textBrowser_ShowRes.textCursor().End)  #文本框显示到底部
        readFile = self.watchFolder + "\\detailedRes\\perRunning\\tempRes.txt"
        with open(readFile, 'r') as sourceFile:
            lines = sourceFile.readlines()  # 读取所有行
            # first_line = lines[0]  # 取第一行
            last_line = lines[-1]  # 取最后一行
            if not ("No" in last_line):
                msg_box = QMessageBox(QMessageBox.Warning, 'Warning', last_line)
                msg_box.exec_()

    

class CheckProcessedFolder(QThread):
    _sum = pyqtSignal(str)  # 信号类型 str
    watchFolder = ""
    checkFlag = True

    def __init__(self, watchFolder):
        super().__init__()
        self.watchFolder = watchFolder
        self.checkFlag = True
 
    def run(self):
        processedFolder = self.watchFolder + "\\ProcessedVideos"
        readFile = self.watchFolder + "\\detailedRes\\perRunning\\tempRes.txt"
        videoNum = 0
        while(self.checkFlag):
            print("Checking thread...")
            if((os.path.exists(processedFolder)) and (os.path.exists(readFile))):
                videoFiles = os.listdir(processedFolder)
                if('.DS_Store' in videoFiles):
                    videoFiles.remove('.DS_Store')
                videoFiles = [x for x in videoFiles if(('.mp4' in x) or ('.MP4' in x))]
                if((len(videoFiles)>videoNum) and (os.access(readFile, os.R_OK))):
                    videoNum = len(videoFiles)
                    with open(readFile, 'r') as sourceFile:
                        fileContent = sourceFile.read()
                    self._sum.emit(fileContent)  # 计算结果完成后，发送结果
                    time.sleep(3)
            time.sleep(3)
        print("Checking thread is going to stop!\n")

    def stop(self):
        self.checkFlag = False



 
if __name__ == "__main__":
    app = QApplication(sys.argv)
    myWin = MyMainWindow()
    # setup stylesheet
    # app.setStyleSheet(qdarkstyle.load_stylesheet_pyqt5())
    app.setStyleSheet(qdarkstyle.load_stylesheet(qt_api='pyqt5', palette=LightPalette()))
    myWin.show()
    sys.exit(app.exec_())    