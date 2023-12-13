import os, sys
import time
import shutil
import pandas as pd
import numpy as np
from datetime import datetime
from multiprocessing import Process, Pipe
from PyQt5.QtWidgets import QMainWindow,QApplication,QWidget,QMessageBox
from PyQt5 import QtWidgets
from PyQt5.QtCore import Qt, QThread, pyqtSignal
from Ui_comboGUI import Ui_MainWindow  #导入你写的界面类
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
        self.comboBox.activated.connect(self.change_choice)
    
    def change_choice(self):
        self.textBrowser.setText('Analyzing...')
        textBrowserFlag = True
        directory = "C:/Users/baili/Documents/GitHub/Drone_project/bailiRes/machineLearningRes/modelOutput/"
        folder = self.comboBox.currentText()
        searchDirec = directory + folder + "/"
        predFiles = os.listdir(searchDirec)
        predFiles = [x for x in predFiles if '.csv' in x]
        # if('.DS_Store' in predFiles):
        #     predFiles.remove('.DS_Store')
        for fileName in predFiles:
            dfPredRes = pd.read_csv(searchDirec + fileName)
            resArr = dfPredRes['tested_positive'].values
            predPositive = np.sum(resArr == 1)
            trueRate = predPositive / len(resArr)
            if(trueRate<0.3):
                continue
            else:
                print("File: "+fileName+" found incidents!")
                beginIdx, endIdx = self.findIncident(resArr.tolist())
                showTextStr = "Incident found in: " + fileName.split('-')[1].split('_pred')[0] + " with the most possible timestamp from " + str(15+beginIdx) + "s to " + str(15+endIdx) + "s !\n"
                if(textBrowserFlag):
                    self.textBrowser.setText(showTextStr)
                    textBrowserFlag = False
                    self.textBrowser.setStyleSheet("font: 10pt \"Consolas\";")
                else:
                    self.textBrowser.append(showTextStr)
                    self.textBrowser.moveCursor(self.textBrowser.textCursor().End)  #文本框显示到底部
                    self.textBrowser.setStyleSheet("font: 10pt \"Consolas\";")
        print("Processing done.\n")

    def findIncident(self, s):
        max = 0
        count = 0
        end = 0
        for i in range(len(s)):
            if (s[i] ==1):
                count+=1
                if (max < count):
                    max = count
                    end = i
            else:
                count = 0
        return (end - max + 1, end + 1)


 
if __name__ == "__main__":
    app = QApplication(sys.argv)
    myWin = MyMainWindow()
    # setup stylesheet
    # app.setStyleSheet(qdarkstyle.load_stylesheet_pyqt5())
    app.setStyleSheet(qdarkstyle.load_stylesheet(qt_api='pyqt5', palette=LightPalette()))
    myWin.show()
    sys.exit(app.exec_())    



