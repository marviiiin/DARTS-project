# ############################################# FOR YOUTUBE ##############################################
# import subprocess
# import time
# import os
# from datetime import datetime


# def get_live_stream_url(youtube_url):
#     # 使用 youtube-dl 获取直播流的URL
#     command = ['youtube-dl', '-g', youtube_url]
#     process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
#     output, error = process.communicate()

#     if process.returncode != 0:
#         print(f"Error getting live stream URL: {error}")
#         return None

#     return output.strip()

# def record_stream(url, output_folder, segment_length=120):
#     timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")  # 生成时间戳
#     output_template = os.path.join(output_folder, f"live_segment_{timestamp}_%03d.mp4")
#     # 使用 ffmpeg 捕获和分割视频流
#     command = [
#         'ffmpeg', '-rw_timeout', '5000000', '-i', url, '-c', 'copy', '-map', '0', '-segment_time', 
#         str(segment_length), '-f', 'segment', '-reset_timestamps', '1', output_template
#     ]
#     subprocess.run(command)


# def main():
#     live_url = "https://www.youtube.com/watch?v=jfKfPfyJRdk&ab_channel=LofiGirl"
#     output_folder = "C:/yoloV4/thermal_90_degrees_phase1/darknet/test_videos/Test/videos/LiveStreaming/"

#     while True:
#         stream_url = get_live_stream_url(live_url)
#         if stream_url:
#             print("Live stream is running.")
#             record_stream(stream_url.decode('utf-8'), output_folder)
#         else:
#             print("Live stream not running, checking again in 60 seconds.")
#             time.sleep(60)

# if __name__ == "__main__":
#     main()




# ##################################################### FOR RTMP SERVER: FAILED! #########################################################
# import subprocess
# import time
# import os
# from datetime import datetime

# def record_stream(rtmp_url, output_folder, segment_length=120):
#     timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
#     output_template = os.path.join(output_folder, f"live_segment_{timestamp}_%03d.mp4")
#     command = [
#         'ffmpeg', '-rw_timeout', '5000000', '-i', rtmp_url, '-c', 'copy', '-map', '0', '-segment_time', 
#         str(segment_length), '-f', 'segment', '-reset_timestamps', '1', output_template
#     ]
#     try:
#         subprocess.run(command, check=True)
#     except subprocess.CalledProcessError:
#         print("Live stream ended or an error occurred.")

# def check_stream(rtmp_url):
#     # 这里的检查是非常基础的，只是尝试连接到RTMP流
#     try:
#         subprocess.run(['ffmpeg', '-i', rtmp_url, '-t', '0'], stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True)
#         return True
#     except subprocess.CalledProcessError:
#         return False

# def main():
#     rtmp_url = "rtmp://127.0.0.1:8888/live/video01"
#     output_folder = "C:/yoloV4/thermal_90_degrees_phase1/darknet/test_videos/Test/videos/LiveStreaming/"

#     while True:
#         if check_stream(rtmp_url):
#             print("Live stream is running.")
#             record_stream(rtmp_url, output_folder)
#         else:
#             print("Live stream not running, checking again in 5 seconds.")
#             time.sleep(5)

# if __name__ == "__main__":
#     main()
            


############################################################ MRTP SUCCESSFUL! ############################################################
import subprocess
import time
from datetime import datetime
import os

def record_stream(rtmp_url, output_folder, segment_length=120):
    # 生成文件名中的时间戳
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    output_template = os.path.join(output_folder, f"live_segment_{timestamp}_%03d.mp4")
    # 构建 ffmpeg 命令
    command = [
        'ffmpeg', '-rw_timeout', '5000000', '-i', rtmp_url, '-c', 'copy', '-map', '0', '-segment_time', 
        str(segment_length), '-f', 'segment', '-reset_timestamps', '1', output_template
    ]
    subprocess.run(command)

def main():
    rtmp_url = "rtmp://131.247.15.242:8888/live/video01"
    output_folder = "C:/yoloV4/thermal_90_degrees_phase1/darknet/test_videos/Test/videos/LiveStreaming/"

    # 检测直播是否在进行的逻辑在这里可能需要更复杂的方法
    # 以下是一个简单的循环，需要根据实际情况调整
    while True:
        try:
            print("Checking live stream...")
            # 尝试记录流，如果直播没有进行，ffmpeg命令会失败
            record_stream(rtmp_url, output_folder)
        except subprocess.CalledProcessError:
            print("Live stream not active. Retrying in 60 seconds.")
            time.sleep(5)


if __name__ == "__main__":
    main()





# ############################################################ MRTP FAILED! ############################################################ssss
# import subprocess
# import time
# from datetime import datetime
# import os
# import threading

# def check_live(rtmp_url):
#     try:
#         # 尝试连接到RTMP流，设置超时时间
#         result = subprocess.run(['ffprobe', '-i', rtmp_url], stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=10)
#         return result.returncode == 0
#     except subprocess.TimeoutExpired:
#         return False

# def record_stream(rtmp_url, output_folder, segment_length=120):
#     timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
#     output_template = os.path.join(output_folder, f"live_segment_{timestamp}_%03d.mp4")
#     command = [
#         'ffmpeg', '-i', rtmp_url, '-c', 'copy', '-map', '0', '-segment_time', 
#         str(segment_length), '-f', 'segment', '-reset_timestamps', '1', output_template
#     ]
#     return subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)

# def monitor_stream(process):
#     while True:
#         output = process.stdout.readline()
#         if output == '' and process.poll() is not None:
#             break
#         if output:
#             print(output.strip())
#     rc = process.poll()
#     return rc

# def main():
#     rtmp_url = "rtmp://131.247.15.242:8888/live/video01"
#     output_folder = "C:/yoloV4/thermal_90_degrees_phase1/darknet/test_videos/Test/videos/LiveStreaming/"

#     while True:
#         print("Checking if live stream has started...")
#         if check_live(rtmp_url):
#             print("Live stream is active. Starting recording...")
#             process = record_stream(rtmp_url, output_folder)
#             monitor = threading.Thread(target=monitor_stream, args=(process,))
#             monitor.start()
#             monitor.join()
#             print("Live stream ended. Checking again in 60 seconds.")
#         else:
#             print("Live stream not active. Retrying in 60 seconds.")
#         time.sleep(60)

# if __name__ == "__main__":
#     main()


