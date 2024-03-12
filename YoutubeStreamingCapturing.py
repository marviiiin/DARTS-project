# import av
# import time
# import os
# import shutil
# from datetime import datetime
# import streamlink

# def capture_and_save_youtube_live_stream(youtube_url, output_folder, watch_folder, segment_duration=120, retry_interval=10):
#     os.makedirs(output_folder, exist_ok=True)
#     os.makedirs(watch_folder, exist_ok=True)

#     while True:
#         try:
#             streams = streamlink.streams(youtube_url)
#             if 'best' not in streams:
#                 raise Exception('No suitable stream found.')

#             live_stream_url = streams['best'].url
#             container = av.open(live_stream_url)

#             while True:
#                 timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
#                 segment_path = os.path.join(output_folder, f"segment_{timestamp}.mp4")
#                 output = av.open(segment_path, mode='w', format='mp4')
#                 stream = output.add_stream(template=container.streams.video[0])

#                 start_time = None
#                 end_time = time.time() + segment_duration
#                 try:
#                     for packet in container.demux():
#                         if time.time() > end_time:
#                             break
#                         if packet.stream.type == 'video':
#                             if start_time is None:
#                                 start_time = packet.dts
#                             packet.dts -= start_time
#                             packet.pts -= start_time
#                             packet.stream = stream
#                             output.mux(packet)
#                 except KeyboardInterrupt:
#                     print("Interrupted by user. Exiting...")
#                     break
#                 finally:
#                     output.close()
#                     shutil.move(segment_path, watch_folder)
        
#         except KeyboardInterrupt:
#             print("Interrupted by user. Exiting...")
#             break
#         except Exception as e:
#             print(f"Error: {e}. Reconnecting in {retry_interval} seconds...")
#             time.sleep(retry_interval)

# if __name__ == "__main__":
#     # youtube_url = 'https://www.youtube.com/watch?v=4xDzrJKXOOY&ab_channel=LofiGirl'
#     youtube_url = 'https://www.youtube.com/watch?v=Wfce__7p2F8&ab_channel=BaiLi'
#     # youtube_url = 'https://youtube.com/live/aRe9utaVe0c'
#     output_folder = 'C:/yoloV4/thermal_90_degrees_phase1/darknet/test_videos/Test/videos/LiveStreaming/'
#     watch_folder = 'C:/yoloV4/thermal_90_degrees_phase1/darknet/test_videos/Test/videos/LiveStreaming/watchFolder'
#     capture_and_save_youtube_live_stream(youtube_url, output_folder, watch_folder)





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
#     timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")  # 生成时间戳
#     output_template = os.path.join(output_folder, f"live_segment_{timestamp}.mp4")
#     # 使用 ffmpeg 捕获和分割视频流
#     command = [
#         'ffmpeg', '-rw_timeout', '5000000', '-i', url, '-c', 'copy', '-map', '0', '-segment_time', 
#         str(segment_length), '-f', 'segment', '-reset_timestamps', '1', output_template
#     ]
#     subprocess.run(command)


# def main():
#     live_url = "https://youtube.com/live/aRe9utaVe0c"
#     live_url = "https://www.youtube.com/watch?v=4xDzrJKXOOY"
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
            


############################################################ RTMP SUCCESSFUL! ############################################################
import subprocess
import time
from datetime import datetime
import os

def record_stream(rtmp_url, output_folder, segment_length):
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
    rtmp_url = "rtmp://131.247.15.242/live/drone01"
    output_folder = "C:/yoloV4/thermal_90_degrees_phase1/darknet/test_videos/Test/videos/LiveStreaming/streamingFolder/"

    # 检测直播是否在进行的逻辑在这里可能需要更复杂的方法
    # 以下是一个简单的循环，需要根据实际情况调整
    while True:
        try:
            print("Checking live stream...")
            # 尝试记录流，如果直播没有进行，ffmpeg命令会失败
            record_stream(rtmp_url, output_folder, 120)
        except subprocess.CalledProcessError:
            print("Live stream not active. Retrying in 60 seconds.")
            time.sleep(5)


if __name__ == "__main__":
    main()





# ############################################################ RTMP FAILED! ############################################################ssss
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


