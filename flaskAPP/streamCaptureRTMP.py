import shutil
import os, sys
import portalocker
from datetime import datetime



def streamCaptureRTMP(rtmp_url, rootFolder, childPipe, segment_length=120):
    # 检测直播是否在进行的逻辑在这里可能需要更复杂的方法
    # 以下是一个简单的循环，需要根据实际情况调整
    streamFlag = True
    while streamFlag:
        try:
            print("Checking live stream...")
            # 尝试记录流，如果直播没有进行，ffmpeg命令会失败
            # record_stream(rtmp_url, streamOutputFolder)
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
                    childPipe.send("STOPED")
                    childPipe.close()
                    break
            except EOFError:
                """ 当out_pipe接受不到输出的时候且输入被关闭的时候，会抛出EORFError，可以捕获并且退出子进程 """
                streamFlag = False
                childPipe.close()
                break
