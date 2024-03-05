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

#             first_pts = None
#             print(f"Segment saving: {output_filename}")
#             for packet in input_stream.demux(video_stream):
#                 if time.time() >= next_segment_time:
#                     break
#                 if packet.dts is not None:  # Ensure proper decoding
#                     # Reset timestamps for each segment to start from 0
#                     if first_pts is None:
#                         first_pts = packet.pts
#                     packet.pts -= first_pts
#                     packet.dts -= first_pts
#                     packet.stream = output_container
#                     output_stream.mux(packet)

#             # Close the current file and start a new one
#             output_stream.close()
#             print(f"Segment saved: {output_filename}")
#             if time.time() >= next_segment_time:
#                 next_segment_time = time.time() + segment_duration

#         except av.AVError as e:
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




from multiprocessing import Process, Event
import av
import os
import time
from datetime import datetime

rtmp_url = "rtmp://131.247.15.242/live/drone01"
save_path = "C:/yoloV4/thermal_90_degrees_phase1/darknet/test_videos/Test/videos/LiveStreaming/streamingFolder"
retry_interval = 5  # Seconds before trying to reconnect
segment_duration = 60  # Duration of each video segment in seconds

def generate_filename(prefix, suffix=".mp4"):
    now = datetime.now()
    date_time = now.strftime("%y%m%d_%H%M%S")
    return f"{prefix}{date_time}{suffix}"

def capture_stream_segment(rtmp_url, save_path, output_filename, segment_duration, connected, stop_event):
    try:
        output_stream = None
        input_stream = av.open(rtmp_url)
        video_stream = next(s for s in input_stream.streams if s.type == 'video')
        output_stream = av.open(os.path.join(save_path, output_filename), mode='w')
        output_container = output_stream.add_stream(template=video_stream)

        first_pts = None
        # streamCnt = 0  # Flag to check if we received any packet during the loop
        connected.set()
        next_segment_time = time.time() + segment_duration
        print(f"Segment saving: {output_filename}")
        for packet in input_stream.demux(video_stream):
            if stop_event.is_set():
                break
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
        connected.clear()
        # if time.time() >= next_segment_time:
        #     next_segment_time = time.time() + segment_duration

    except Exception as e:
        print(f"Error occurred: {e}")
        if output_stream is not None:
            output_stream.close()

    except KeyboardInterrupt:
        print("Exiting...")
        if output_stream is not None:
            output_stream.close()

    finally:
        print('Finally Part!')
        connected.clear()
        if output_stream is not None:
            print(f"Segment saved: {output_filename}")
            output_stream.close()

def check_live(rtmp_url, check_live_event):
    try:
        input_stream = av.open(rtmp_url)
        video_stream = next(s for s in input_stream.streams if s.type == 'video')
        print("check_live_event set!")
        check_live_event.set()
        return
        
    except Exception as e:
        print(f"Error occurred: {e}")
        return

def capture_stream_segmented(rtmp_url, save_path, segment_duration):
    try:
        liveStreamFlag = True
        connected = Event()
        stop_event = Event()
        check_live_event = Event()
        process = None
        processCheck = None
        while liveStreamFlag:
            check_fail_cnt = 0
            connected.clear()
            stop_event.clear()
            check_live_event.clear()
            output_filename = generate_filename("", "-omission.mp4")
            process = Process(target=capture_stream_segment, args=(rtmp_url, save_path, output_filename, segment_duration, connected, stop_event))
            process.start()
            process.join(timeout=retry_interval)
            if not connected.is_set():
                print("Connection timeout or failed. Trying to reconnect...")
                process.terminate()  # Attempt to terminate the process
                process.join()  # Clean up
                time.sleep(retry_interval)
                continue
            else:
                # process.join()
                while liveStreamFlag:
                    check_live_event.clear()
                    processCheck = Process(target=check_live, args=(rtmp_url, check_live_event))
                    processCheck.start()
                    processCheck.join(timeout=retry_interval)
                    print(f"Checking Live...{check_fail_cnt}")
                    if not connected.is_set():
                        if process is not None:
                            process.terminate()
                            process.join()
                        if processCheck is not None:
                            processCheck.terminate()
                            processCheck.join()
                        break
                    if not check_live_event.is_set():
                        check_fail_cnt += 1
                        if check_fail_cnt > 3:
                            # Live stops
                            liveStreamFlag = False
                            stop_event.set()
                            time.sleep(2)
                            if process is not None:
                                process.terminate()
                                process.join()
                            if processCheck is not None:
                                processCheck.terminate()
                                processCheck.join()
                            break
                    else:
                        check_fail_cnt = 0
    except Exception as e:
        print(f'Error: {e}')
        # if process is not None:
        #     stop_event.set()
        #     time.sleep(2)
        #     process.terminate()
        #     process.join()  # Clean up
    finally:
        if process is not None:
            process.terminate()
            process.join()
        if processCheck is not None:
            processCheck.terminate()
            processCheck.join()
            
if __name__ == '__main__':

    if not os.path.exists(save_path):
        os.makedirs(save_path)

    capture_stream_segmented(rtmp_url, save_path, segment_duration)

