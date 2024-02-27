# import shutil
# import os, sys
# import portalocker
# from datetime import datetime



# def streamCaptureRTMP(rtmp_url, rootFolder, childPipe, segment_length=120):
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




import av
import datetime
import time

root_folder = "C:/yoloV4/thermal_90_degrees_phase1/darknet/test_videos/Test/videos/LiveStreaming/"
rtmp_url = "rtmp://131.247.15.242/live/drone01"
resolution = (640, 412)
frame_rate = 25
segment_duration = 120  # 2分钟

def record_segment(start_time):
    filename = root_folder + f"omission-{start_time.strftime('%Y%m%d_%H%M%S')}.mp4"
    output = av.open(filename, mode='w')
    stream = output.add_stream('h264', rate=frame_rate)
    stream.width, stream.height = resolution
    stream.pix_fmt = 'yuv420p'
    return output, stream

def main():
    while True:  # 外层循环：持续监测直播状态
        try:
            # 尝试打开RTMP流
            input_stream = av.open(rtmp_url)
            # 检查是否有视频流
            if not input_stream.streams.video:
                raise av.AVError("No video stream found in the RTMP stream.")
            
            start_time = datetime.datetime.now()
            output, stream = record_segment(start_time)
            frame_count = 0

            try:
                for packet in input_stream.demux():
                    if not packet.stream.type == 'video':
                        continue  # 忽略非视频包
                    for frame in packet.decode():
                        if frame_count % (int(input_stream.streams.video[0].average_rate // frame_rate)) == 0:
                            frame.pts = None  # 重置时间戳
                            output.mux(stream.encode(frame))
                        frame_count += 1
                        
                        # 检查是否到达分段时间
                        if (datetime.datetime.now() - start_time).total_seconds() >= segment_duration:
                            output.mux(stream.encode())
                            output.close()
                            start_time = datetime.datetime.now()
                            output, stream = record_segment(start_time)
                            frame_count = 0
            except av.AVError as e:
                print(f"Error while processing stream: {e}")
            finally:
                if output:
                    output.mux(stream.encode())
                    output.close()
                print("Current segment recording ended. Checking for new live stream...")
        except (av.AVError, TypeError) as e:
            print(f"Failed to open RTMP stream or no video stream found: {e}. Retrying in 5 seconds...")
            time.sleep(5)

if __name__ == "__main__":
    main()


