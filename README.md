# SAMurai

Local napari tool with YOLO detection, SAM segmentation, manual review, and measurement export. Version **0.10.7**.

![image](https://github.com/Englundlab/SAMurai/blob/main/GUI%20display.png)

## Install SAMurai

For Mac, download the preview ZIP under **Assets**. It includes Python and the YOLO detector and runs on CPU. Windows setup uses the source installation below. Download the SAM checkpoint separately. [Mac preview downloads](https://github.com/Englundlab/SAMurai/releases) · [SAM checkpoint from Meta](https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth)

<details>
<summary>Windows source installation</summary>

Extract the source and install **64-bit Python 3.12** with the Python launcher. Open PowerShell in the extracted source folder and run:

```powershell
cd repository
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
```

Copy the SAM checkpoint to `repository/model/SAM/SAM.pth`. The source includes `repository/model/yolo/Model_2.pt`.

From `repository/`, start SAMurai:

```powershell
.\.venv\Scripts\python.exe run.py --device cpu
```

For NVIDIA CUDA 12.8, use `/cu128` in the PyTorch install command and start with `--device auto`. For model verification and tests, run `tools/verify_models.py` and `tools/run_tests.py` with the same Python. [Model manifest](repository/model/manifest.json) · [Training examples](training/)

</details>

<details>
<summary>Mac (Apple Silicon)</summary>

Requires an M-series Mac with macOS 13 or later.

1. Extract `SAMurai-0.10.7-macOS-arm64-preview.zip` onto your Mac’s internal drive. Keep the `Python` and `SAMurai` folders together.
2. Put `sam_vit_h_4b8939.pth` in `CellSeg_Mac/SAMurai/model/SAM/`.
3. Double-click `CellSeg_Mac/SAMurai/Start SAMurai.command`. First launch sets up the bundled libraries offline. Keep Terminal open while you use the app.

Folder layout after adding the SAM checkpoint:

```text
CellSeg_Mac/
├── Python/                         (included)
└── SAMurai/
    ├── Start SAMurai.command
    └── model/
        ├── yolo/
        │   └── Amy_Mahsa.pt         (included)
        └── SAM/
            └── sam_vit_h_4b8939.pth (add this file)
```

To start SAMurai from Terminal, type `cd` followed by a space, drag the extracted `SAMurai` folder into Terminal, and press Return. Then run:

```bash
/bin/bash "Start SAMurai.command"
```

For setup checks, see `TROUBLESHOOTING.txt` in the bundle.

</details>

## Test the workflow

Open a small 2D spheroid image in a new project. Run YOLO, review the boxes, run SAM, and review the masks. Set the pixel size and units before exporting. Reopen the project to check that your edits were saved.

Use **Correct lighting for all images (optional)** before YOLO if the images need it. In box review, use **Select / resize boxes** to drag a selection or Shift-click several boxes. Press **Delete** to remove them or mark them for deletion and remove them together. Use **Ctrl+Z** to undo an edit.
