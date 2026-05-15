"""
Full pipeline script: Format darknet output -> Generate trajectories -> Train CNN -> Ready for dashboard.
Run with: python run_full_pipeline.py
"""
import os, sys, re, csv, time, math, random
import numpy as np
import pandas as pd
import cv2 as cv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image, ImageOps
from io import BytesIO
import torch
from torch.autograd import Variable
from torchvision import transforms, datasets
from torch.utils.data import Dataset, DataLoader, Subset
from sklearn.model_selection import train_test_split
from sklearn.metrics import precision_score, recall_score, f1_score, roc_auc_score

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

def setup_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

setup_seed(7)

# ============= CONFIGURATION =============
FILE_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_PATH = os.path.join(FILE_DIR, "bailiRes", "wholeDataset3s_new_56px_fixy")
DARKNET_RES_DIR = os.path.join(ROOT_PATH, "darknetRes", "trajLen_3")
MIDDLE_FILES_DIR = os.path.join(ROOT_PATH, "middleFiles", "trajLen_3")
DATASET_DIR = os.path.join(ROOT_PATH, "dataset3s")
MODEL_DIR = os.path.join(ROOT_PATH, "modelRes3s", "CNN_simple")
VIDEO_BASE = "C:/yoloV4/thermal_90_degrees_phase1/darknet/test_videos/Test/videos/baili"

VIDEO_FRAME = 25
VIDEO_WIDTH = 640
VIDEO_HEIGHT = 512
DETECT_INTERVAL = 3
TRAJ_LEN = VIDEO_FRAME * 3  # 3-second trajectories (75 frames)
SLIDING_WINDOW = VIDEO_FRAME  # 1 second

SPEED_BACKGROUND_DICT = {"10_27_22": 3.03, "09_19_22": 1.56, "09_10_21": 2.78, "05_31_22": 3.66}
DEFAULT_SPEED = 3.03

# Videos grouped by class
INCIDENT_VIDEOS = {
    'left-8_24_22_I_75_incidentUpstream3_C': (0, 999),
    'right-8_24_22_I_75_incidentUpstream1_C': (0, 999),
    'right-8_24_22_I_75_incidentDownstream1': (0, 999),
    'right-8_24_22_I_75_incidentUpstream4': (0, 999),
    'right-8_24_22_I_75_incidentUpstream5': (0, 999),
    'right-4_20_22_Road_Ranger_Incident_2_1_C': (0, 999),
    'left-4_20_22_Road_Ranger_Incident_2_3': (0, 999),
    'left-4_20_22_Road_Ranger_Incident_2_4': (0, 999),
    'left-9_19_22_Bearss_Ave_I_275_S_Ramp1_C': (0, 999),
    'left-9_19_22_Bearss_Ave_I_275_S_Ramp2': (0, 999),
    'right-9_19_22_Bearss_Ave_I_275_S_Ramp4': (0, 999),
}
CONGESTION_VIDEOS = {
    'left-2_14_23_I_75_exit_265_1_C': (0, 999),
    'right-2_14_23_I_75_exit_265_4': (0, 999),
    'left-2_14_23_I_75_exit_265_3_C': (0, 999),
}
NORMAL_VIDEOS = [
    'left-2_14_23_I_75_exit_265_5',
    'right-2_14_23_I_75_exit_265_2',
    'right-2_14_23_I_75_exit_265_6',
    'left-5_31_22_Road_Ranger_3',
    'left-Uncongested_conditions_videos1',
    'right-Congested_conditions_Videos',
    'left-Dual_Controller_Test_3_8_23_I_4_ramp_to_I_75_N1',
    'left-Dual_Controller_Test_3_8_23_I_75_N1',
    'right-Dual_Controller_Test_3_8_23_I_4_ramp_to_I_75_N2',
]

# ============= STEP 1: FORMAT DARKNET OUTPUT =============
def format_darknet_output():
    print("\n" + "="*60)
    print("STEP 1: Formatting darknet output files")
    print("="*60)
    os.makedirs(DARKNET_RES_DIR, exist_ok=True)
    original_files = [f for f in os.listdir(DARKNET_RES_DIR) if f.endswith('_original.txt')]
    for orig_file in original_files:
        fmt_file = orig_file.replace('_original.txt', '_formatted.txt')
        fmt_path = os.path.join(DARKNET_RES_DIR, fmt_file)
        if os.path.exists(fmt_path):
            print(f"  SKIP (already formatted): {fmt_file}")
            continue
        print(f"  Formatting: {orig_file}")
        with open(os.path.join(DARKNET_RES_DIR, orig_file), 'r') as inFile:
            with open(fmt_path, 'w') as outFile:
                frame = 0
                nextLineFlag = False
                tempNum = 0
                outFile.write('frame,x,y,width,height\n')
                counter = 0
                for line in inFile:
                    if line[0:1] == 'F':
                        frame += 1
                    if line[0:8] == "vehicle:" or nextLineFlag:
                        if not nextLineFlag:
                            tempStr = line.split('%')[0]
                            tempNum = int(tempStr.split(' ')[1])
                        if "Stream" in line:
                            nextLineFlag = True
                            continue
                        if tempNum >= 70:
                            result1 = re.search(r'left_x:(.*?)top_y:', line)
                            result2 = re.search(r'top_y:(.*?)width:', line)
                            result3 = re.search(r'width:(.*?)height:', line)
                            result4 = line[(line.index("height:")+7):len(line)-2]
                            if result1 and result2 and result3:
                                newLine = f"{frame}, {int(result1.group(1))}, {int(result2.group(1))}, {int(result3.group(1))}, {int(result4)}\n"
                                outFile.write(newLine)
                                counter += 1
                            if nextLineFlag:
                                nextLineFlag = False
        print(f"    -> {counter} vehicle detections")

# ============= STEP 2: GENERATE TRAJECTORY IMAGES =============
def generate_trajectories():
    print("\n" + "="*60)
    print("STEP 2: Generating trajectory images")
    print("="*60)

    dataset_dirs = {}
    for cls in [0, 1, 2]:
        d = os.path.join(DATASET_DIR, "gray", "trajLen_3", str(cls))
        os.makedirs(d, exist_ok=True)
        dataset_dirs[cls] = d
    os.makedirs(MIDDLE_FILES_DIR, exist_ok=True)

    # Find all formatted files
    formatted_files = [f for f in os.listdir(DARKNET_RES_DIR) if f.endswith('_formatted.txt')]
    fig_idx = 0

    for fmt_file in formatted_files:
        video_name = fmt_file.replace('_formatted.txt', '')
        print(f"\n  Processing: {video_name}")

        # Determine background direction and video path
        direction = video_name.split('-')[0]  # left or right
        # Find the video file
        video_path = None
        for subdir in ['left', 'right']:
            for ext in ['.MP4', '.mp4']:
                candidate = os.path.join(VIDEO_BASE, subdir, video_name + ext)
                if os.path.exists(candidate):
                    video_path = candidate
                    break
            if video_path:
                break

        if not video_path:
            print(f"    WARNING: Video not found for {video_name}, skipping")
            continue

        # Determine class label
        if video_name in INCIDENT_VIDEOS:
            incident_flag = 2
        elif video_name in CONGESTION_VIDEOS:
            incident_flag = 1
        else:
            incident_flag = 0

        # Get background speed
        date_key = video_name.split('-')[0]
        # Try to extract date from video name
        parts = video_name.split('-')
        if len(parts) > 1:
            date_candidate = parts[1].split('_')[0] + '_' + '_'.join(parts[1].split('_')[1:3]) if len(parts[1].split('_')) >= 3 else ""
        speed_bg = DEFAULT_SPEED
        for key in SPEED_BACKGROUND_DICT:
            if key in video_name:
                speed_bg = SPEED_BACKGROUND_DICT[key]
                break
        speed_bg_left = speed_bg - 0.2

        print(f"    Direction: {direction}, Class: {incident_flag}, Speed: {speed_bg}")

        # Read formatted detections
        df = pd.read_csv(os.path.join(DARKNET_RES_DIR, fmt_file))
        df = df[df['frame'].notnull()]
        df = df.astype(int)
        df = df.set_index('frame', drop=True)

        # LK params
        lk_params = dict(winSize=(30, 30), maxLevel=3,
                        criteria=(cv.TERM_CRITERIA_EPS | cv.TERM_CRITERIA_COUNT, 10, 0.03))

        cap = cv.VideoCapture(video_path)
        trajectory_lists = []
        prev_gray = None
        video_fig_count = 0

        while True:
            suc, frame = cap.read()
            if frame is None:
                break

            frame_gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
            frame_idx = cap.get(cv.CAP_PROP_POS_FRAMES)

            # Track existing trajectories with optical flow
            if len(trajectory_lists) > 0 and prev_gray is not None:
                selected_idx = []
                selected_last_points = []
                new_trajectory_lists = []
                for idx, sublist in enumerate(trajectory_lists):
                    if sublist and (sublist[-1] is not None) and (not pd.isna(sublist[-1])):
                        selected_idx.append(idx)
                        selected_last_points.append(sublist[-1])
                if selected_last_points:
                    p0 = np.float32(selected_last_points).reshape(-1, 1, 2)
                    p1, _st, _err = cv.calcOpticalFlowPyrLK(prev_gray, frame_gray, p0, None, **lk_params)
                    p0r, _st, _err = cv.calcOpticalFlowPyrLK(frame_gray, prev_gray, p1, None, **lk_params)
                    d = abs(p0-p0r).reshape(-1, 2).max(-1)
                    good = d < 2
                    height, width = frame_gray.shape[:2]
                    valid = (p1[:, 0, 0] >= 0) & (p1[:, 0, 0] < width) & (p1[:, 0, 1] >= 0) & (p1[:, 0, 1] < height)
                    good = good & valid
                    fill_map = {}
                    for idx_val, (x, y), good_flag in zip(selected_idx, p1.reshape(-1, 2), good):
                        fill_map[idx_val] = (x, y) if good_flag else np.nan
                    for idx_val in range(len(trajectory_lists)):
                        sublist = trajectory_lists[idx_val]
                        new_val = fill_map.get(idx_val, np.nan)
                        sublist.append(new_val)
                        if not (pd.isna(new_val) and len(sublist) >= TRAJ_LEN and all(pd.isna(x) for x in sublist[-TRAJ_LEN:])):
                            new_trajectory_lists.append(sublist)
                else:
                    for idx_val in range(len(trajectory_lists)):
                        sublist = trajectory_lists[idx_val]
                        sublist.append(np.nan)
                        if not (len(sublist) >= TRAJ_LEN and all(pd.isna(x) for x in sublist[-TRAJ_LEN:])):
                            new_trajectory_lists.append(sublist)
                trajectory_lists = new_trajectory_lists

            # Detect new vehicles
            if frame_idx % DETECT_INTERVAL == 0:
                if frame_idx in df.index:
                    bb_potential = df.loc[frame_idx].to_numpy()
                    bb_potential = np.atleast_2d(bb_potential)
                    if len(trajectory_lists) == 0:
                        for x, y, w, h in bb_potential:
                            trajectory_lists.append([np.nan]*int(frame_idx) + [(x+w/2, y+h/2)])
                    else:
                        selected_last_points = []
                        for sublist in trajectory_lists:
                            if sublist and (sublist[-1] is not None) and (not pd.isna(sublist[-1])):
                                selected_last_points.append(sublist[-1])
                        if selected_last_points:
                            for x, y, w, h in bb_potential:
                                new_traj_flag = True
                                for x_center, y_center in selected_last_points:
                                    if x_center <= x+w+30 and x_center >= x-30 and y_center <= y+h and y_center >= y:
                                        new_traj_flag = False
                                        break
                                if new_traj_flag:
                                    trajectory_lists.append([np.nan]*int(frame_idx) + [(x+w/2, y+h/2)])
                        else:
                            for x, y, w, h in bb_potential:
                                trajectory_lists.append([np.nan]*int(frame_idx) + [(x+w/2, y+h/2)])

            # Generate trajectory images at each sliding window
            if (frame_idx % SLIDING_WINDOW == 0) and (frame_idx >= TRAJ_LEN):
                selected_lists = [x[-TRAJ_LEN:] for x in trajectory_lists]
                selectedTrajectories = []
                for sublist in selected_lists:
                    x_list, y_list = [], []
                    for idx_val, ele in enumerate(sublist):
                        if isinstance(ele, tuple):
                            if direction == "left":
                                x_list.append(ele[0] - speed_bg_left * idx_val)
                            else:
                                x_list.append(ele[0] + speed_bg * idx_val)
                            y_list.append(ele[1])
                    if len(x_list) >= 1 and (len(x_list) == 1 or (x_list[-1] - x_list[0]) >= 0):
                        selectedTrajectories.append([x_list, y_list])

                # Draw and save
                buffer = BytesIO()
                fig, ax = plt.subplots(figsize=(2.24, 2.24))
                if direction == "left":
                    ax.set_xlim([-TRAJ_LEN*speed_bg_left, VIDEO_WIDTH])
                else:
                    ax.set_xlim([0, VIDEO_WIDTH + TRAJ_LEN*speed_bg])
                ax.set_ylim([0, VIDEO_HEIGHT])
                ax.invert_yaxis()
                ax.axis('off')
                for drawTraj in selectedTrajectories:
                    ax.plot(drawTraj[0], drawTraj[1], color='black', linewidth=1)
                fig.savefig(buffer, format="png", dpi=100)
                buffer.seek(0)
                plot_img = Image.open(buffer).convert("L")
                inverted_img = ImageOps.invert(plot_img)
                save_path = os.path.join(dataset_dirs[incident_flag], f"{fig_idx}_{incident_flag}.png")
                inverted_img.save(save_path, format="PNG")
                plot_img.close()
                inverted_img.close()
                plt.close(fig)
                fig_idx += 1
                video_fig_count += 1

            prev_gray = frame_gray

        cap.release()
        print(f"    -> Generated {video_fig_count} trajectory images (class {incident_flag})")

    # Print dataset summary
    for cls in [0, 1, 2]:
        count = len(os.listdir(dataset_dirs[cls]))
        print(f"  Class {cls}: {count} images")
    print(f"  Total: {fig_idx} images")

# ============= STEP 4: TRAIN CNN =============
class Net(torch.nn.Module):
    def __init__(self):
        super(Net, self).__init__()
        self.conv1 = torch.nn.Sequential(torch.nn.Conv2d(3, 32, 3, 1, 1), torch.nn.ReLU(), torch.nn.AvgPool2d(2))
        self.conv2 = torch.nn.Sequential(torch.nn.Conv2d(32, 64, 3, 1, 1), torch.nn.ReLU(), torch.nn.AvgPool2d(2))
        self.conv3 = torch.nn.Sequential(torch.nn.Conv2d(64, 64, 3, 1, 1), torch.nn.ReLU(), torch.nn.AvgPool2d(2))
        self.dense = torch.nn.Sequential(
            torch.nn.Linear(64 * 7 * 7, 1024), torch.nn.ReLU(), torch.nn.Dropout(0.5),
            torch.nn.Linear(1024, 512), torch.nn.BatchNorm1d(512), torch.nn.ReLU(), torch.nn.Dropout(0.3),
            torch.nn.Linear(512, 128), torch.nn.ReLU(),
            torch.nn.Linear(128, 3)
        )
    def forward(self, x):
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)
        x = x.view(x.size(0), -1)
        return self.dense(x)

def convert_to_rgb(image):
    return image.convert('RGB') if image.mode == 'RGBA' else image

def train_cnn():
    print("\n" + "="*60)
    print("STEP 4: Training CNN model")
    print("="*60)
    os.makedirs(MODEL_DIR, exist_ok=True)

    dataset_path = os.path.join(DATASET_DIR, "gray", "trajLen_3")
    transform = transforms.Compose([transforms.Lambda(convert_to_rgb), transforms.Resize((56, 56)), transforms.ToTensor()])

    dataset = datasets.ImageFolder(root=dataset_path, transform=transform)
    targets = [label for _, label in dataset.imgs]
    print(f"  Total dataset size: {len(dataset)}")
    print(f"  Class distribution: {np.bincount(targets)}")

    if len(dataset) < 10:
        print("  ERROR: Not enough data to train. Need at least 10 images.")
        return None

    train_indices, temp_indices = train_test_split(
        np.arange(len(targets)), test_size=0.4, stratify=targets, random_state=7)
    val_indices, test_indices = train_test_split(
        temp_indices, test_size=0.5, stratify=np.array(targets)[temp_indices], random_state=7)

    train_dataset = Subset(dataset, train_indices)
    val_dataset = Subset(dataset, val_indices)
    test_dataset = Subset(dataset, test_indices)

    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)

    print(f"  Train: {len(train_dataset)}, Val: {len(val_dataset)}, Test: {len(test_dataset)}")

    model = Net().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.0001)
    loss_func = torch.nn.CrossEntropyLoss()
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.1, patience=10)

    best_val_loss = float('inf')
    best_model_weights = None
    patience = 20
    n_patience = 0

    for epoch in range(100):
        # Train
        model.train()
        train_loss, train_acc = 0., 0.
        for batch_x, batch_y in train_loader:
            batch_x, batch_y = batch_x.to(device), batch_y.to(device)
            out = model(batch_x)
            loss = loss_func(out, batch_y)
            train_loss += loss.item()
            train_acc += (torch.max(out, 1)[1] == batch_y).sum().item()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        # Validate
        model.eval()
        val_loss, val_acc = 0., 0.
        with torch.no_grad():
            for batch_x, batch_y in val_loader:
                batch_x, batch_y = batch_x.to(device), batch_y.to(device)
                out = model(batch_x)
                val_loss += loss_func(out, batch_y).item()
                val_acc += (torch.max(out, 1)[1] == batch_y).sum().item()

        avg_val_loss = val_loss / len(val_dataset)
        scheduler.step(avg_val_loss)

        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            best_model_weights = model.state_dict().copy()
            n_patience = 0
        else:
            n_patience += 1

        if (epoch + 1) % 10 == 0 or epoch == 0:
            print(f"  Epoch {epoch+1}: Train Loss={train_loss/len(train_dataset):.4f} Acc={train_acc/len(train_dataset):.4f} | Val Loss={avg_val_loss:.4f} Acc={val_acc/len(val_dataset):.4f}")

        if n_patience >= patience:
            print(f"  Early stopping at epoch {epoch+1}")
            break

    # Save best model
    model.load_state_dict(best_model_weights)
    model_path = os.path.join(MODEL_DIR, "gray_trajLen_3_model.pth")
    model_scripted = torch.jit.script(model)
    model_scripted.save(model_path)
    print(f"  Model saved to: {model_path}")

    # Test evaluation
    model.eval()
    y_true, y_pred = [], []
    with torch.no_grad():
        for batch_x, batch_y in test_loader:
            batch_x, batch_y = batch_x.to(device), batch_y.to(device)
            out = model(batch_x)
            y_true.extend(batch_y.cpu().numpy())
            y_pred.extend(torch.max(out, 1)[1].cpu().numpy())

    acc = sum(np.array(y_true) == np.array(y_pred)) / len(y_true)
    print(f"  Test Accuracy: {acc:.4f}")

    return model_path

# ============= MAIN =============
if __name__ == '__main__':
    print("DARTS Full Pipeline")
    print(f"Root: {ROOT_PATH}")

    # Step 1: Format darknet output
    format_darknet_output()

    # Step 2: Generate trajectory images
    generate_trajectories()

    # Step 4: Train CNN
    model_path = train_cnn()

    if model_path:
        print("\n" + "="*60)
        print("PIPELINE COMPLETE!")
        print(f"Trained model: {model_path}")
        print("="*60)
    else:
        print("\nPipeline failed - check errors above")
