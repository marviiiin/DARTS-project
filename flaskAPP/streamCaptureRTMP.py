# import shutil
# import os, sys
# import portalocker
# from datetime import datetime
# import subprocess
# import time



# def streamCaptureRTMP(rtmp_url, rootFolder, childPipe, segment_length=60):
#     # 检测直播是否在进行的逻辑在这里可能需要更复杂的方法
#     # 以下是一个简单的循环，需要根据实际情况调整
#     streamFlag = True
#     while streamFlag:
#         try:
#             print("Checking live stream...")
#             # 尝试记录流，如果直播没有进行，ffmpeg命令会失败
#             # record_stream(rtmp_url, streamOutputFolder)
#             # 生成文件名中的时间戳
#             timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
#             output_template = os.path.join(rootFolder+'streamingFolder/', f"live_segment_{timestamp}_%03d.mp4")
#             moveTOTemplate = os.path.join(rootFolder+'watchFolder/', f"live_segment_{timestamp}_%03d.mp4")
#             # 构建 ffmpeg 命令
#             command = [
#                 'ffmpeg', '-rw_timeout', '5000000', '-i', rtmp_url, '-c', 'copy', '-map', '0', '-segment_time', 
#                 str(segment_length), '-f', 'segment', '-reset_timestamps', '1', output_template
#             ]
#             # subprocess.run(command)
#             # 捕获 stderr
#             subprocess.run(command, stderr=subprocess.PIPE, text=True, check=True)
#         except subprocess.CalledProcessError as e:
#             # print("Live stream not active. Retrying in 3 seconds.")
#             print(f"Error occurred: {e.stderr}. Retrying in 3 seconds.")
#             time.sleep(3)
#         else:
#             shutil.move(output_template, moveTOTemplate)

#         # try:
#         #     shutil.move(output_template, moveTOTemplate)
#         # except Exception:
#         #     print("Error in move files...")
            
#         print("Streaming process listening...")
#         if(childPipe.poll()):
#             try:
#                 msg = childPipe.recv()
#                 if(msg=="STOP"):
#                     print("Streaming process stops!")
#                     streamFlag = False
#                     childPipe.send("STOPED")
#                     childPipe.close()
#                     break
#             except EOFError:
#                 """ 当out_pipe接受不到输出的时候且输入被关闭的时候，会抛出EORFError，可以捕获并且退出子进程 """
#                 streamFlag = False
#                 childPipe.close()
#                 break




# import av
# import os
# import time
# from datetime import datetime

# rtmp_url = "rtmp://131.247.15.242/live/drone01"
# save_path = "C:/yoloV4/thermal_90_degrees_phase1/darknet/test_videos/Test/videos/LiveStreaming/streamingFolder"
# retry_interval = 5  # Seconds before trying to reconnect
# segment_duration = 60  # Duration of each video segment in seconds

# def generate_filename(prefix, suffix=".mp4"):
#     """Generate a filename with the current datetime."""
#     now = datetime.now()
#     date_time = now.strftime("%y%m%d_%H%M%S")
#     return f"{prefix}{date_time}{suffix}"

# def capture_stream_segmented(rtmp_url, save_path, segment_duration):
#     next_segment_time = time.time() + segment_duration
#     output_stream = None

#     while True:
#         output_filename = generate_filename("", "-omission.mp4")
#         output_filepath = os.path.join(save_path, output_filename)

#         try:
#             input_stream = av.open(rtmp_url)
#             video_stream = next(s for s in input_stream.streams if s.type == 'video')
#             output_stream = av.open(output_filepath, mode='w')
#             output_container = output_stream.add_stream(template=video_stream)

#             for packet in input_stream.demux(video_stream):
#                 if time.time() >= next_segment_time:
#                     break
#                 if packet.dts is not None:  # Ensure proper decoding
#                     packet.stream = output_container
#                     output_stream.mux(packet)

#             # Close the current file and start a new one
#             output_stream.close()
#             print(f"Segment saved: {output_filename}")
#             if time.time() >= next_segment_time:
#                 next_segment_time = time.time() + segment_duration

#         except Exception as e:           # av.AVError
#             print(f"Error occurred: {e}")
#             if output_stream is not None:
#                 output_stream.close()
#             time.sleep(retry_interval)
#             continue

#         except KeyboardInterrupt:
#             print("Exiting...")
#             if output_stream is not None:
#                 output_stream.close()
#             break

#         finally:
#             if output_stream is not None:
#                 output_stream.close()

# if not os.path.exists(save_path):
#     os.makedirs(save_path)

# capture_stream_segmented(rtmp_url, save_path, segment_duration)


import av
import os
import time
from datetime import datetime

rtmp_url = "rtmp://131.247.15.242/live/drone01"
save_path = "C:/yoloV4/thermal_90_degrees_phase1/darknet/test_videos/Test/videos/LiveStreaming/streamingFolder"
retry_interval = 5  # Seconds before trying to reconnect
segment_duration = 60  # Duration of each video segment in seconds

def generate_filename(prefix, suffix=".mp4"):
    """Generate a filename with the current datetime."""
    now = datetime.now()
    date_time = now.strftime("%y%m%d_%H%M%S")
    return f"{prefix}{date_time}{suffix}"

def capture_stream_segmented(rtmp_url, save_path, segment_duration):
    next_segment_time = time.time() + segment_duration
    output_stream = None

    while True:
        output_filename = generate_filename("", "-omission.mp4")
        output_filepath = os.path.join(save_path, output_filename)

        try:
            input_stream = av.open(rtmp_url)
            video_stream = next(s for s in input_stream.streams if s.type == 'video')
            output_stream = av.open(output_filepath, mode='w')
            output_container = output_stream.add_stream(template=video_stream)

            first_pts = None
            print(f"Segment saving: {output_filename}")
            for packet in input_stream.demux(video_stream):
                if time.time() >= next_segment_time:
                    break
                if packet.dts is not None:  # Ensure proper decoding
                    # Reset timestamps for each segment to start from 0
                    if first_pts is None:
                        first_pts = packet.pts
                    packet.pts -= first_pts
                    packet.dts -= first_pts
                    packet.stream = output_container
                    output_stream.mux(packet)

            # Close the current file and start a new one
            output_stream.close()
            print(f"Segment saved: {output_filename}")
            if time.time() >= next_segment_time:
                next_segment_time = time.time() + segment_duration

        except av.AVError as e:
            print(f"Error occurred: {e}")
            if output_stream is not None:
                output_stream.close()
            time.sleep(retry_interval)
            continue

        except KeyboardInterrupt:
            print("Exiting...")
            if output_stream is not None:
                output_stream.close()
            break

        finally:
            if output_stream is not None:
                output_stream.close()

if not os.path.exists(save_path):
    os.makedirs(save_path)

capture_stream_segmented(rtmp_url, save_path, segment_duration)
