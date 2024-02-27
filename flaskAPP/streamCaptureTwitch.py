import streamlink
import av
import shutil
import os, sys
from datetime import datetime
import time
import portalocker
import requests
from multiprocessing import Event

stream_url = 'https://www.twitch.tv/lbdhr'   # 'https://www.twitch.tv/lbdhr'
output_resolution = (640, 512)
frame_rate = 25
# Twitch API相关信息
CLIENT_ID = "syo418isqbahtwk2ddbba10uze77p9"
CLIENT_SECRET = "hc5n5a3fp4a9tofqpqubfd1zjbxzmj"  # 这里填入你的OAuth令牌
STREAM_USER = "lbdhr"

def get_oauth_token(client_id, client_secret):
    url = 'https://id.twitch.tv/oauth2/token'
    payload = {
        'client_id': client_id,
        'client_secret': client_secret,
        'grant_type': 'client_credentials'
    }
    response = requests.post(url, data=payload)
    response_data = response.json()

    if 'access_token' in response_data:
        return response_data['access_token']
    else:
        raise Exception("Failed to get OAuth token")

def check_user_stream(stream_user, client_id, oauth_token):
    headers = {
        'Client-ID': client_id,
        'Authorization': f'Bearer {oauth_token}'
    }
    url = f'https://api.twitch.tv/helix/streams?user_login={stream_user}'
    response = requests.get(url, headers=headers)
    data = response.json()

    is_live = 'data' in data and len(data['data']) > 0
    return is_live

def streamCaptureTwitch(rootFolder, video_direction, shutdown_event, outputFile, segment_duration=120, retry_interval=5):
    output_folder = rootFolder+'streamingFolder/'
    watch_folder = rootFolder+'watchFolder/'
    os.makedirs(output_folder, exist_ok=True)
    os.makedirs(watch_folder, exist_ok=True)
    with open(outputFile, 'a') as file:
        portalocker.lock(file, portalocker.LOCK_EX)
        file.write('Stream capture process started!\n')
        portalocker.unlock(file)

    while (not shutdown_event.is_set()):
        try:
            # # 获取OAuth令牌
            # oauth_token = get_oauth_token(CLIENT_ID, CLIENT_SECRET)
            # # print("oauth_token is: %s" % oauth_token)

            # # 检查指定用户的直播状态
            # is_live = check_user_stream(STREAM_USER, CLIENT_ID, oauth_token)
            # if is_live:
            #     print(f'{STREAM_USER} is currently live!')
            #     with open(outputFile, 'a') as file:
            #         portalocker.lock(file, portalocker.LOCK_EX)
            #         file.write(f'{STREAM_USER} is currently live!\n')
            #         portalocker.unlock(file)
            # else:
            #     raise Exception(f"{STREAM_USER} is not alive!")
            
            print('Parsing live broadcast url...')
            with open(outputFile, 'a') as file:
                portalocker.lock(file, portalocker.LOCK_EX)
                file.write('Parsing live broadcast url...\n')
                portalocker.unlock(file)
            streams = streamlink.streams(stream_url)
            if 'best' not in streams:
                raise Exception('No suitable stream found.')

            live_stream_url = streams['best'].url
            # print(f'live_stream_url: {live_stream_url}')
            container = av.open(live_stream_url)

            while (not shutdown_event.is_set()):
                print('Recording live broadcast...')
                with open(outputFile, 'a') as file:
                    portalocker.lock(file, portalocker.LOCK_EX)
                    file.write('Recording live broadcast...\n')
                    portalocker.unlock(file)
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                segment_path = output_folder + f'{timestamp}' + '-' + video_direction + ".mp4"
                # segment_path = os.path.join(output_folder, f"segment_{timestamp}.mp4")
                output = av.open(segment_path, mode='w', format='mp4')
                # # 创建输出流
                # stream = output.add_stream('mpeg4', rate=frame_rate)
                # stream.width, stream.height = output_resolution
                # stream.pix_fmt = 'yuv420p'

                # Original creating output stream
                stream = output.add_stream(template=container.streams.video[0], rate=frame_rate)
                stream.width, stream.height = output_resolution
                stream.pix_fmt = 'yuv420p'

                start_time = None
                end_time = time.time() + segment_duration
                try:
                    # for packet in container.demux():
                    for frame in container.decode(video=0):
                        if ((time.time() >= end_time) or shutdown_event.is_set()):
                            break
                        # 重新调整帧大小并编码
                        frame = frame.reformat(width=640, height=512, format='yuv420p')
                        packet = stream.encode(frame)
                        # if packet.stream.type == 'video':
                        if packet:
                            # if start_time is None:
                            #     start_time = packet.dts
                            # packet.dts -= start_time
                            # packet.pts -= start_time
                            # packet.stream = stream
                            output.mux(packet)
                except Exception as e:
                    print(f"Interrupted by {e}. Exiting...")
                    with open(outputFile, 'a') as file:
                        portalocker.lock(file, portalocker.LOCK_EX)
                        file.write('Interrupted by user. Exiting...\n')
                        portalocker.unlock(file)
                finally:
                    # # 循环结束，确保编码器冲刷所有帧到文件
                    # packet = stream.encode(None)
                    # if packet:
                    #     output.mux(packet)
                    # Original code
                    output.close()
                    shutil.move(segment_path, watch_folder)
                    print('Finished one video clip recording!\nStreaming process listening...')
                    with open(outputFile, 'a') as file:
                        portalocker.lock(file, portalocker.LOCK_EX)
                        file.write('Finished one video clip recording!\nStreaming process listening...\n')
                        portalocker.unlock(file)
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

shutdown_event = Event()
streamCaptureTwitch("C:/yoloV4/thermal_90_degrees_phase1/darknet/test_videos/Test/videos/LiveStreaming/", 'Omission', shutdown_event,\
                     "C:/yoloV4/thermal_90_degrees_phase1/darknet/test_videos/Test/videos/LiveStreaming/TwitchOutput.txt", segment_duration=120, retry_interval=5)