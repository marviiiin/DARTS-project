import streamlink
import av
import shutil
import os, sys
from datetime import datetime
import time
import portalocker

def streamCaptureYouTube(youtube_url, rootFolder, childPipe, video_direction, outputFile, segment_duration=120, retry_interval=5):
    streamFlag = True
    output_folder = rootFolder+'streamingFolder/'
    watch_folder = rootFolder+'watchFolder/'
    os.makedirs(output_folder, exist_ok=True)
    os.makedirs(watch_folder, exist_ok=True)
    with open(outputFile, 'w') as file:
        portalocker.lock(file, portalocker.LOCK_EX)
        file.write('Stream capture process started!\n')
        portalocker.unlock(file)

    while streamFlag:
        try:
            print('Parsing live broadcast url...')
            with open(outputFile, 'a') as file:
                portalocker.lock(file, portalocker.LOCK_EX)
                file.write('Parsing live broadcast url...\n')
                portalocker.unlock(file)
            streams = streamlink.streams(youtube_url)
            if 'best' not in streams:
                raise Exception('No suitable stream found.')

            live_stream_url = streams['best'].url
            container = av.open(live_stream_url)

            while True:
                print('Recording live broadcast...')
                with open(outputFile, 'a') as file:
                    portalocker.lock(file, portalocker.LOCK_EX)
                    file.write('Recording live broadcast...\n')
                    portalocker.unlock(file)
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
                                        with open(outputFile, 'a') as file:
                                            portalocker.lock(file, portalocker.LOCK_EX)
                                            file.write('Streaming process stops!\n')
                                            portalocker.unlock(file)
                                        streamFlag = False
                                        childPipe.send("STOPED")
                                        childPipe.close()
                                        break
                            except (OSError, BrokenPipeError, EOFError):
                                """ 当out_pipe接受不到输出的时候且输入被关闭的时候，会抛出EORFError，可以捕获并且退出子进程 """
                                print("Streaming process stops!")
                                with open(outputFile, 'a') as file:
                                    portalocker.lock(file, portalocker.LOCK_EX)
                                    file.write('Streaming process stops!\n')
                                    portalocker.unlock(file)
                                streamFlag = False
                                childPipe.send("STOPED")
                                childPipe.close()
                                break
                except Exception:
                    print("Interrupted by user. Exiting...")
                    with open(outputFile, 'a') as file:
                        portalocker.lock(file, portalocker.LOCK_EX)
                        file.write('Interrupted by user. Exiting...\n')
                        portalocker.unlock(file)
                    break
                finally:
                    output.close()
                    shutil.move(segment_path, watch_folder)
                    print('Finished one video clip recording!\nStreaming process listening...')
                    with open(outputFile, 'a') as file:
                        portalocker.lock(file, portalocker.LOCK_EX)
                        file.write('Finished one video clip recording!\nStreaming process listening...\n')
                        portalocker.unlock(file)
                    try:
                        if(childPipe.poll()):
                            msg = childPipe.recv()
                            if(msg=="STOP"):
                                print("Streaming process stops!")
                                with open(outputFile, 'a') as file:
                                    portalocker.lock(file, portalocker.LOCK_EX)
                                    file.write('Streaming process stops!\n')
                                    portalocker.unlock(file)
                                streamFlag = False
                                childPipe.send("STOPED")
                                childPipe.close()
                                break
                    except Exception:
                        """ 当out_pipe接受不到输出的时候且输入被关闭的时候，会抛出EORFError，可以捕获并且退出子进程 """
                        print("Streaming process stops!")
                        with open(outputFile, 'a') as file:
                            portalocker.lock(file, portalocker.LOCK_EX)
                            file.write('Streaming process stops!\n')
                            portalocker.unlock(file)
                        streamFlag = False
                        childPipe.send("STOPED")
                        childPipe.close()
                        break
        except Exception as e:
            print(f"Error: {e}. Reconnecting in {retry_interval} seconds...")
            with open(outputFile, 'a') as file:
                portalocker.lock(file, portalocker.LOCK_EX)
                file.write(f"Error: {e}. Reconnecting in {retry_interval} seconds...")
                portalocker.unlock(file)
            time.sleep(retry_interval)
        finally:
            print("Streaming process listening...")
            with open(outputFile, 'a') as file:
                portalocker.lock(file, portalocker.LOCK_EX)
                file.write('Streaming process listening...\n')
                portalocker.unlock(file)
            try:
                if(childPipe.poll()):
                    msg = childPipe.recv()
                    if(msg=="STOP"):
                        print("Streaming process stops!")
                        with open(outputFile, 'a') as file:
                            portalocker.lock(file, portalocker.LOCK_EX)
                            file.write('Streaming process stops!\n')
                            portalocker.unlock(file)
                        streamFlag = False
                        childPipe.send("STOPED")
                        childPipe.close()
                        break
            except (OSError, BrokenPipeError, EOFError):
                """ 当out_pipe接受不到输出的时候且输入被关闭的时候，会抛出EORFError，可以捕获并且退出子进程 """
                print("Streaming process stops!")
                with open(outputFile, 'a') as file:
                    portalocker.lock(file, portalocker.LOCK_EX)
                    file.write('Streaming process stops!\n')
                    portalocker.unlock(file)
                streamFlag = False
                childPipe.send("STOPED")
                childPipe.close()
                break