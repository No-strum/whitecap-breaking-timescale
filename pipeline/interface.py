from cProfile import label
from json import load
import os
import numpy as np
import cv2
import mplcursors
import functools
import tkinter as tk
import random

import matplotlib.pyplot as plt
from typing import List

from tqdm import tqdm
import sys
sys.path.append(os.path.abspath(os.path.dirname(__file__)))  
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from load_mat import read_mat_file, read_label_file
# from functions import * # no global
import functions
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import scipy.io

class WhitecapViewer:
    def __init__(self, master, display_image_folder:str, mat: str, image_folder: str, mask: str, xyz_folder: str, post_folder: str,
                 L_p=None):
        self.master = master
        self.L_p = L_p   # dominant wavelength 2*pi*cp^2/g (m) for the S_wf lines; None = lines not drawn
        self.master.title("Whitecap Viewer")

        try:
            # self.labels_1 = read_label_file(glob.glob(os.path.join(post_folder, 'manualQC_frames_1-*.mat'))[0])
            self.labels_1 = read_label_file(post_folder + 'labels.mat')
        except:
            self.labels_1 = None
        try:
            self.labels_2 = read_label_file(post_folder + 'all_metrics10_Full_connect.mat')
        except:
            self.labels_2 = None
        
        self.P = scipy.io.loadmat(post_folder + 'probability.mat', squeeze_me=True, struct_as_record=False)['P']  # shape (num_whitecaps, 4)
        self.mat = mat
        self.labels_1 = dict(list(self.labels_1.items())[:1000])
        # self.labels_1 = dict([item for item in list(self.labels_1.items()) if item[1] == 2])
        # self.labels_1 = dict([item for item in list(self.labels_1.items()) if item[0] == 34922 or item[0] == 4052 or item[0] == 67966])
        self.whitecaps = read_mat_file(mat, self.labels_1)
        
        # self.whitecaps = read_mat_file(mat, criteria="cb_OF_mag_EV<2 and tA0>10") # cb_OF_mag_EV tA0 
        self.xyz_folder = xyz_folder
        self.xyz = None

        self.image_folder = image_folder

        # Load original images
        self.display_image_folder = display_image_folder

        self.mask = cv2.imread(mask, cv2.IMREAD_GRAYSCALE)
        # Generate unique colors for each whitecap
        self.colors = {whitecap.id: (random.randint(0, 255), random.randint(0, 255), random.randint(0, 255)) for whitecap in self.whitecaps}

        self.current_frame = 1 # 8076 17826 11636 15609 19551 20243 536 8486 9916 10066 11105 11590 13036 13107 14045 14051 14311 15609 16228 17717  17851 17920 19664 20237
        self.current_whitecap = 0
        self.ID_track = 0
        self.cursors = []
        
        self.fig, self.ax = plt.subplots(figsize=(16, 12))
        self.ax.axis('off')
        self.fig.show()
        plt.ion()
        self.xlim = None
        self.ylim = None

        self.vis_hist = tk.BooleanVar()
        self.switch_hist = tk.Checkbutton(master, text="Histogram", variable=self.vis_hist,
                                          command=lambda: self.toggle_switch("hist"), onvalue=True, offvalue=False)
        self.switch_hist.pack(pady=10)

        self.vis_direc = tk.BooleanVar()
        self.switch_direc = tk.Checkbutton(master, text="Direction", variable=self.vis_direc,
                                           command=lambda: self.toggle_switch("direc"), onvalue=True, offvalue=False)
        self.switch_direc.pack(pady=10)
        
        self.vis_z = tk.BooleanVar()
        self.switch_z = tk.Checkbutton(master, text="Elevation", variable=self.vis_z,
                                           command=lambda: self.toggle_switch("z"), onvalue=True, offvalue=False)
        self.switch_z.pack(pady=10)

        self.vis_u = tk.BooleanVar()
        self.switch_u = tk.Checkbutton(master, text="Velocity", variable=self.vis_u,
                                           command=lambda: self.toggle_switch("u"), onvalue=True, offvalue=False)
        self.switch_u.pack(pady=10)

        self.vis_NED = tk.BooleanVar()
        self.switch_NED = tk.Checkbutton(master, text="NED", variable=self.vis_NED,
                                           command=lambda: self.toggle_switch("NED"), onvalue=True, offvalue=False)
        self.switch_NED.pack(pady=10)
        
        self.vis_A = tk.BooleanVar()
        self.switch_A = tk.Checkbutton(master, text="A", variable=self.vis_A,
                                           command=lambda: self.toggle_switch("A"), onvalue=True, offvalue=False)
        self.switch_A.pack(pady=10)

        # Create buttons
        self.prev_button = tk.Button(self.master, text="Previous", command=self.prev_frame)
        self.prev_button.pack(side=tk.LEFT)

        self.next_button = tk.Button(self.master, text="Next", command=self.next_frame)
        self.next_button.pack(side=tk.RIGHT)

        # Frame jump input and button
        self.frame_jump_entry = tk.Entry(self.master)
        self.frame_jump_entry.pack(side=tk.BOTTOM)
        self.frame_jump_button = tk.Button(self.master, text="Go", command=self.jump_to_frame)
        self.frame_jump_button.pack(side=tk.BOTTOM)

        self.generate_video_button = tk.Button(self.master, text="Generate 600-frame Video", command=self.generate_video)
        self.generate_video_button.pack(side=tk.TOP)

        self.display_frame(self.current_frame)

    def jump_to_frame(self):
        try:
            frame = int(self.frame_jump_entry.get())
        except (ValueError, AttributeError):  # empty string or invalid
            frame = self.current_frame
        self.display_frame(frame)
        self.current_frame = frame

    def generate_video(self):
        import matplotlib.animation as animation

        frames_to_generate = 300
        start_frame = self.current_frame
        images = []

        for i in tqdm(range(start_frame, start_frame + frames_to_generate)):
            self.display_frame(i)
            self.fig.canvas.draw()
            img = np.frombuffer(self.fig.canvas.buffer_rgba(), dtype=np.uint8)
            img = img.reshape(self.fig.canvas.get_width_height()[::-1] + (4,))
            img = img[:, :, :3]
            images.append(img.copy())

        height, width, _ = images[0].shape
        video_path = f'whitecaps/generated_{os.path.basename(os.path.dirname(self.display_image_folder))}_{start_frame}.mp4'
        out = cv2.VideoWriter(video_path, cv2.VideoWriter_fourcc(*'mp4v'), 12, (width, height))

        for img in images:
            out.write(cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
        out.release()
        print(f"Video saved to {video_path}")

    def toggle_switch(self, label):
        if label == "hist":
            print("Histogram switch is", "ON" if self.vis_hist.get() else "OFF")
            if self.vis_hist.get() == True:
                self.hists = []
                self.hist_fig, self.hist_ax = plt.subplots(figsize=(6,4.5))
                self.hist_ax2 = self.hist_ax.twinx()
                self.im_hist = None
                self.colorbar_hist = self.hist_fig.colorbar(self.im_hist, ax=self.hist_ax)
            else:
                if hasattr(self, 'hist_fig'):
                    self.hist_fig.clf()
                    plt.close(self.hist_fig)
                
        elif label == "direc":
            print("Direction switch is", "ON" if self.vis_direc.get() else "OFF")
            if self.vis_direc.get() == True:
                self.dires = []
                self.dire_fig, self.dire_ax = plt.subplots(figsize=(6,4.5), subplot_kw={'projection': 'polar'})
                self.dire_fig2, self.dire_ax2 = plt.subplots(figsize=(6,4.5))
                self.im_dire = None
                self.colorbar_dir = self.dire_fig.colorbar(self.im_dire, ax=self.dire_ax)
            else:
                if hasattr(self, 'dire_fig'):
                    self.dire_fig.clf()
                    plt.close(self.dire_fig)
                if hasattr(self, 'dire_fig2'):
                    self.dire_fig2.clf()
                    plt.close(self.dire_fig2)
                if hasattr(self, 'dire_ax'):
                    self.dire_ax.cla()
                    self.dire_ax2.cla()
                    self.dire_ax = None
                    self.dire_ax2 = None
        elif label == "z":
            print("Elevation switch is", "ON" if self.vis_z.get() else "OFF")
            if self.vis_z.get() == True:
                self.zt = []
                self.zs = []
                self.zs1 = []
                self.zs2 = []
                self.z_fig, self.z_ax = plt.subplots(figsize=(6,4.5))
                self.zs_fig, self.zs_ax = plt.subplots(figsize=(6,4.5))
            else:
                if hasattr(self, 'z_fig'):
                    self.z_fig.clf()
                    plt.close(self.z_fig)
                    self.zs_fig.clf()
                    plt.close(self.zs_fig)
                if hasattr(self, 'z_ax'):
                    self.z_ax.cla()
                    self.z_ax = None
                    self.zs_ax.cla()
                    self.zs_ax = None
                    
        elif label == "u":
            print("Velocity switch is", "ON" if self.vis_u.get() else "OFF")
            if self.vis_u.get() == True:
                self.vs = []
                self.v_fig, self.v_ax = plt.subplots(figsize=(6,4.5))
                # self.v0_fig, self.v0_ax = plt.subplots(figsize=(6,4.5), subplot_kw={'projection': 'polar'})
                self.im_v = None
                self.colorbar_v = self.v_fig.colorbar(self.im_v, ax=self.v_ax)
            else:
                if hasattr(self, 'v_fig'):
                    self.v_fig.clf()
                    plt.close(self.v_fig)
                    # self.v0_fig.clf()
                    # plt.close(self.v0_fig)
                if hasattr(self, 'v_ax'):
                    self.v_ax.cla()
                    self.v_ax = None
                    self.v0_ax.cla()
                    self.v0_ax = None
        elif label == "NED":
            print("Normalized Evolving Distance is", "ON" if self.vis_NED.get() else "OFF")
            if self.vis_NED.get() == True:
                self.NED = []
                self.NED_fig, self.NED_ax = plt.subplots(figsize=(6,4.5))
            else:
                if hasattr(self, 'NED_fig'):
                    self.NED_fig.clf()
                    plt.close(self.NED_fig)
                if hasattr(self, 'NED_ax'):
                    self.NED_ax.cla()
                    self.NED_ax = None
        elif label == "A":
            print("Area switch is", "ON" if self.vis_A.get() else "OFF")
            if self.vis_A.get() == True:
                self.A_fig, self.A_ax = plt.subplots(figsize=(6,4.5))
            else:
                if hasattr(self, 'A_fig'):
                    self.A_fig.clf()
                    plt.close(self.A_fig)
                if hasattr(self, 'A_ax'):
                    self.A_ax.cla()
                    self.A_ax = None
    
    def display_frame(self, frame_index: int):
        if hasattr(self, 'cursors'):
            for cursor in self.cursors:
                cursor.remove()  # Remove each cursor
        else:
            self.cursors = []  # Initialize the list if not exists

        self.ax.cla() 
        self.ax.axis('off')
        self.ax.set_title('Whitecap Tracking - original - frame: {}'.format(frame_index - 1), fontsize=20) # Here, frame_index and self.current_frame is 1-based(be consistent with matlab.mat), so we subtract 1 to match the image file naming 
                                                                                                                # while the array index, display interface title, and image naming system is 0-based
        if self.xlim is not None and self.ylim is not None:
            self.ax.set_xlim(self.xlim)
            self.ax.set_ylim(self.ylim)

        ori_image_path = os.path.join(self.display_image_folder, f'{frame_index - 1:08d}.png')
        ori_image = cv2.imread(ori_image_path)

        ## Apply the mask to the image
        if self.mask is not None:
            contours, _ = cv2.findContours(self.mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(ori_image, contours, -1, color=(255, 255, 255), thickness=2)

        self.ax.imshow(cv2.cvtColor(ori_image, cv2.COLOR_BGR2RGB))
        if self.xlim is None and self.ylim is None:
            self.xlim = self.ax.get_xlim()
            self.ylim = self.ax.get_ylim()

        whitecap_mean_dire = []
        line = None
        # Draw the whitecaps
        for (w, whitecap) in enumerate(self.whitecaps):
            if whitecap.start_frame <= frame_index <= whitecap.end_frame:
                boundary_index = frame_index - whitecap.start_frame
                if boundary_index < len(whitecap.boundary):
                    # if whitecap.tau_degas <= 0.06:
                    #     print(f"{whitecap.id} tau_degas is outsider. Checke please\n")
                    # if whitecap.tau_degas/ whitecap.tau_decay >= 1:
                    #     print(f"{whitecap.id} tau_degas is greater than tau_decay. Checke please\n")
                    whitecap_mean_dire.append(whitecap.cb_OF_dir_EV)

                    color = self.colors[whitecap.id]
                    try:
                        if self.labels_1[whitecap.id] != -1: # Normal testing MODE
                            try:
                                if self.labels_1[whitecap.id] == 1:
                                    color = (0, 255, 0)
                                elif self.labels_1[whitecap.id] == -1:
                                    color = (150, 150, 150)
                                elif self.labels_1[whitecap.id] == 2:
                                    color = (255, 255, 0)
                                else:
                                    color = (255, 0, 0)
                            except:
                                color = self.colors[whitecap.id]
                        elif self.labels_1[whitecap.id] != -1 and self.labels_2[whitecap.id] != -1: # SVM comparison MODE
                            if self.labels_1[whitecap.id] == 1 and self.labels_2[whitecap.id] == 1:
                                # True positive
                                color = (0, 255, 0) 
                            elif self.labels_1[whitecap.id] != 1 and self.labels_2[whitecap.id] == 1:
                                # False positive
                                color = (255, 0, 0) 
                            elif self.labels_1[whitecap.id] == 1 and self.labels_2[whitecap.id] != 1:
                                # True negative
                                color = (255, 0, 0) 
                            elif self.labels_1[whitecap.id] != 1 and self.labels_2[whitecap.id] != 1:
                                # False negative
                                color = (0, 255, 0) 
                    except: # label file is none 
                        color = self.colors[whitecap.id]
                    # color = self.colors[whitecap.id]
                    boundary = whitecap.boundary[boundary_index]
                    points_boundary = np.array(boundary)
                    line, = self.ax.plot(points_boundary[:, 0], points_boundary[:, 1], color=np.array(color) / 255.0, lw=0.5)
                    hole_boundary = whitecap.hole_boundary[boundary_index]
                    hole_points = [point for point in hole_boundary if not np.isnan(point).any()]
                    hole_points = np.array(hole_points)
                    hole_points = hole_points.reshape(-1, 2)
                    line, = self.ax.plot(hole_points[:, 0], hole_points[:, 1], color=np.array(color) / 255.0, lw=0.25)

                    # Draw the velocity vector
                    if boundary_index < len(whitecap.boundary) - 1:
                        pos = whitecap.pos[boundary_index + 1] # assume frame_index is 1, and w.start_frame is 1 as well, the image should be 000000000, and to call the pos of frame 1, we need w.boundary[0] and w.pos[1]
                        if pos.size == 0 or np.all(np.isnan(pos)):
                            continue
                        points_shift = np.array(pos)
                        line, = self.ax.plot(points_shift[:, 0], points_shift[:, 1], color=np.array(color) / 255.0, lw=0.5)

                        # draw the order of the points
                        # for i_ in range(len(points_shift) - 1):
                        #     if np.isnan(points_shift[i_][0]) or np.isnan(points_shift[i_ + 1][0]):
                        #         continue
                        #     dx = points_shift[i_ + 1][0].astype(np.int32) - points_shift[i_][0].astype(np.int32)
                        #     dy = points_shift[i_ + 1][1].astype(np.int32) - points_shift[i_][1].astype(np.int32)
                        #     self.ax.quiver(points_shift[i_][0], points_shift[i_][1], dx, dy, color='white', angles='xy', scale_units='xy', scale=1, width=0.0015)



                        optical_flow = whitecap.vel[boundary_index + 1] # match the vector to the boundary
                        flow_points = np.array(optical_flow)
                        leading_edge_indice = np.array(whitecap.leading_edge_indice[boundary_index + 1])
                        leading_edge = np.array(points_shift[leading_edge_indice == 1])
                        leading_flow = np.array(flow_points[leading_edge_indice == 1])
                        # check if points size is equal to flow_points size
                        if points_shift.shape[0] != flow_points.shape[0]:
                            points_shift = points_shift[:flow_points.shape[0]]
                            print("?")
                        # self.ax.quiver(points_shift[:, 0], points_shift[:, 1], flow_points[:, 0], flow_points[:, 1], color=np.array(color) / 255.0, angles='xy', scale_units='xy', scale=1, width=0.0015)
                        self.ax.quiver(leading_edge[:, 0], leading_edge[:, 1], leading_flow[:, 0], leading_flow[:, 1], color=np.array(color) / 255.0, angles='xy', scale_units='xy', scale=1, width=0.0015)
                    
                        # highlight the leading edge of the whitecap
                        # potential problem: won't work for the whitecap after lookback function
                        # leading_edge_indice_ori = [whitecap.cb_OF_ori[boundary_index + 1] == 1][0]
                        # leading_edge_ori = np.array(points_shift[leading_edge_indice_ori])
                        # self.ax.scatter(leading_edge_ori[:, 0], leading_edge_ori[:, 1], color='blue', s=1, label='Leading Edge - Original')
                        # self.ax.scatter(leading_edge[:, 0], leading_edge[:, 1], color='blue', s=1, label='Leading Edge')
                        
                    cursor = mplcursors.cursor(line, hover=True)
                    self.cursors.append(cursor)  # Store the cursor for removal later
                    
                    def on_hover(sel, whitecap=whitecap, w=w, boundary_index=boundary_index):
                        self.xlim = self.ax.get_xlim()
                        self.ylim = self.ax.get_ylim()
                        sel.annotation.get_bbox_patch().set_alpha(1)
                        sel.annotation.set_text(f"ID: {whitecap.id}\n Residual Foam Probability: {self.P[w,0]:.3f}\n Active Breaking Probability: {self.P[w,1]:.3f}\n Overlap Probability: {self.P[w,2]:.3f}\n Other Probability: {self.P[w,3]:.3f}\n ")
                        # sel.annotation.set_text(f"ID: {whitecap.id}\n Tau decay: {whitecap.tau_decay:.3f} \n tau_growth: {whitecap.tau_growth:.3f} \n  Tau_degas: {whitecap.tau_degas:.3f} \n")
                        
                        # labels_1_status = f"labels_1_status: {self.labels_1[whitecap.id]}" if self.labels_1 is not None else "labels_1_status: N/A"
                        # labels_2_status = f"labels_2_status: {self.labels_2[whitecap.id]}" if self.labels_2 is not None else "labels_2_status: N/A"
                        # sel.annotation.set_text(
                        #     f"ID: {whitecap.id}\n{labels_1_status}\n{labels_2_status}\n"
                        # )

                        if self.vis_hist.get() == False and self.vis_direc.get() == False and self.vis_z.get() == False and self.vis_u.get() == False and self.vis_NED.get() == False and self.vis_A.get() == False:
                            return

                        t_A0_index = round(whitecap.t_A0 * 12)
                        # os.makedirs(f'whitecaps/{whitecap.id}', exist_ok=True)
                        if self.vis_hist.get() == True:
                            if whitecap.id != self.current_whitecap or len(self.hists) == 0:
                                self.hists =[]
                                print("Calculating histograms...")
                                for i in tqdm(range(whitecap.end_frame - whitecap.start_frame - 1)):
                                    hist = functions.calculate_hist_inside_boundry(self.image_folder, whitecap=whitecap, boundary_index=i)
                                    self.hists.append(hist)
                            # Draw the histogram
                            print("updating histogram plot...")
                            self.hist_ax.cla()
                            self.hist_ax2.cla()
                            functions.plot_hist(self.hist_ax, self.hist_ax2, np.array(self.hists), whitecap, boundary_index)
                        
                        if self.vis_direc.get() == True:
                            num_bins = 72
                            bin_edges = np.linspace(-180, 180, num=num_bins + 1)  # 360 bins of 1°
                            if whitecap.id != self.current_whitecap or len(self.dires) == 0:
                                self.dires = []
                                self.dire_ax2.cla()
                               
                                print("Calculating directions...")
                                for i in tqdm(range(whitecap.end_frame - whitecap.start_frame - 2)):
                                    # _, dire = calculate_dire(whitecap=whitecap, boundary_index=i, mode="ij")
                                    angles_deg_world, magnitudes = functions.calculate_dire(whitecap=whitecap, boundary_index=i, mode="xyz")
                                    dire, _ = np.histogram(angles_deg_world, bins=bin_edges, weights=magnitudes) 
                                    # check if dire is empty
                                    if len(dire) == 0:
                                        continue
                                    self.dires.append(dire)
                                
                                # Calculate summed direction histogram
                                print("Drawing direction histogram...")
                                dires = np.sum(self.dires[:t_A0_index], axis=0)
                                bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2
                                widths = np.diff(bin_edges)

                                # Remove bins where dires is zero (to remove empty edges)
                                nonzero_mask = dires > 0
                                dires_nonzero = dires[nonzero_mask]
                                bin_centers_nonzero = bin_centers[nonzero_mask]
                                widths_nonzero = widths[nonzero_mask]

                                # Center the distribution: shift so the peak is at 0 degrees
                                if len(dires_nonzero) > 0:
                                    peak_idx = np.argmax(dires_nonzero)
                                    peak_angle = bin_centers_nonzero[peak_idx]
                                    # Shift angles so that peak_angle becomes 0
                                    centered_angles = ((bin_centers_nonzero - peak_angle + 180) % 360) - 180
                                    sort_idx = np.argsort(centered_angles)
                                    centered_angles = centered_angles[sort_idx]
                                    dires_centered = dires_nonzero[sort_idx]
                                    widths_centered = widths_nonzero[sort_idx]
                                else:
                                    centered_angles = bin_centers_nonzero
                                    dires_centered = dires_nonzero
                                    widths_centered = widths_nonzero

                                self.dire_ax2.bar(centered_angles, dires_centered, width=widths_centered, align='center', color='skyblue', edgecolor='black')
                                self.dire_ax2.plot(centered_angles, dires_centered, color='yellow', linewidth=2, label='Mean Optical Flow Direction Distribution')
                                self.dire_ax2.tick_params(axis='x', labelsize=15)
                                self.dire_ax2.tick_params(axis='y', labelsize=15)
                                self.dire_ax2.set_title(f"Relative (to Mean Direction of the Whitecap) Directional Distribution of the Whole Event {whitecap.id}", fontsize=20, fontweight='bold')
                                self.dire_ax2.set_xlabel("Angle (degrees)", fontsize=18)
                                self.dire_ax2.set_ylabel("Frequency", fontsize=18)
                                self.dire_ax2.grid(color='gray', linestyle='--', linewidth=0.5)
                                self.dire_fig2.canvas.draw()
                                self.dire_fig2.show()
                                # self.dire_fig2.savefig(f'whitecaps/{whitecap.id}/theta1D.png', bbox_inches='tight', dpi=600)
                                    

                            # Draw the histogram
                            self.dire_ax.cla()
                            print("updating direction plot...")
                            functions.plot_dir(self.dire_ax, np.array(self.dires), whitecap, boundary_index)

                        if self.vis_A.get() == True:
                            self.A_ax.cla()
                            functions.plot_A(self.A_ax, whitecap, boundary_index)

                        if hasattr(self, 'vis_z') and self.vis_z.get() == True:
                            if whitecap.id != self.current_whitecap or len(self.zt) == 0:
                                print("Calculating elevations...")
                                self.zt = functions.calculate_elevations_temporal(self.xyz_folder, whitecap)
                                # self.zs = functions.calculate_elevations_spatial(self.xyz_folder, whitecap, dilate_range_factor=0.25)
                                # self.zs1 = calculate_elevations_spatial(self.xyz_folder, whitecap, dilate_range_factor=1)
                                # self.zs2 = calculate_elevations_spatial(self.xyz_folder, whitecap, dilate_range_factor=0.125/2)
                            if self.L_p is None:   # cp not set in main()
                                print("cp not set: S_wf elevation lines skipped")
                                zl = xs_lines = ys_lines = np.empty((0, 1))
                            else:
                                zl, xs_lines, ys_lines = functions.calculate_elevations_line(self.xyz_folder, whitecap, boundary_index=boundary_index, L_p=self.L_p)

                            print("updating elevations plot...")
                            self.z_ax.cla()
                            functions.plot_zt(self.z_ax, self.zt, whitecap, boundary_index)

                            self.zs_ax.cla()
                            # functions.plot_zs(self.zs_ax, np.array(self.zs), whitecap, boundary_index, zs1=np.array(self.zs1), zs2=np.array(self.zs2))
                            if self.L_p is not None:
                                functions.plot_zl(self.zs_ax, zl, xs_lines, ys_lines, whitecap, 0, L_p=self.L_p)

                        if hasattr(self, 'vis_u') and self.vis_u.get() == True:
                            self.v_ax.cla()
                            self.v0_ax.cla()
                            if whitecap.id != self.current_whitecap or len(self.vs) == 0:
                                self.v0_ax.cla()
                                self.vs = []
                                print("Calculating velovity...")
                                for i in tqdm(range(whitecap.end_frame - whitecap.start_frame - 2)):
                                    _, magnitudes = functions.calculate_dire(whitecap=whitecap, boundary_index=i, mode="xyz")
                                    self.vs.append(magnitudes * 12)
                                
                            print("updating velovity plot...")    
                            functions.plot_vs(self.v_ax, self.vs, whitecap, boundary_index)
                            # velocity_polar plot (optional)
                            # print("updating velovity plot...")
                            # plot_v_ins(self.v0_ax, self.vs, whitecap, boundary_index)
                        
                        if hasattr(self, 'vis_NED') and self.vis_NED.get() == True:
                            self.NED_ax.cla()
                            self.NED = functions.calculate_NED(whitecap)
                            functions.plot_NED(self.NED_ax, self.NED, whitecap, boundary_index)

                        self.current_whitecap = whitecap.id

                    cursor.connect("add", functools.partial(on_hover, whitecap=whitecap, w=w, boundary_index=boundary_index))
        
        # if self.vis_direc.get() == True:
        #     from scipy.stats import circmean
        #     self.dire_all_ax.cla()
        #     directions_rad = np.deg2rad(whitecap_mean_dire)
        #     num_bins = 36 
        #     bin_edges = np.linspace(-np.pi, np.pi, num_bins + 1)
        #     hist, _ = np.histogram(directions_rad, bins=bin_edges)
        #     bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2

        #     mean_direction_deg = circmean(whitecap_mean_dire, high=180, low=-180)
        #     mean_direction_rad = np.deg2rad(mean_direction_deg)

        #     self.dire_all_ax.set_theta_zero_location("N")  # 0 at top
        #     self.dire_all_ax.set_theta_direction(-1)       # Clockwise
        #     norm = matplotlib.colors.Normalize(vmin=min(hist), vmax=max(hist))
        #     colors = matplotlib.cm.viridis(norm(hist))  # Map values to colors

        #     # Plot bars with color gradient
        #     bars = self.dire_all_ax.bar(bin_centers, hist, width=(2 * np.pi / num_bins), bottom=0, color=colors)
        #     self.dire_all_ax.plot([mean_direction_rad, mean_direction_rad], [0, max(hist)], color='red', linewidth=2, label=f'Mean: {mean_direction_deg:.1f}°')

        #     self.dire_all_ax.legend(loc='upper right')
        #     self.dire_all_ax.set_title(f"Whitecaps Direction Distribution in frame: {frame_index}", fontsize=20)
        #     self.dire_all_fig.canvas.draw()
        #     self.dire_all_fig.show()

        


    def next_frame(self):
        self.current_frame += 1
        self.display_frame(self.current_frame)

    def prev_frame(self):
        if self.current_frame > 0:
            self.current_frame -= 1
            self.display_frame(self.current_frame)


def main():
    root = tk.Tk()

    # root_folder = 'Z:/AWDAT/DATA/'
    # # root_folder = 'Z:/WASS/wass_test/whole_data/'
    # # display_image_folder = root_folder + 'AWDAT/pre_processing_Z/overlay'
    # display_image_folder = root_folder + 'undistorted'
    # image_folder = root_folder + 'AWDAT/pre_processing_Z/diff_img'
    # mask = root_folder + 'AWDAT/pre_processing_Z/tracking_mask.png'
    # xyz_folder = root_folder + 'wassncplot'
    # # mat = root_folder + 'AWDAT/post_processing_Z/WC_lookback_applied.mat'
    # mat = root_folder + 'AWDAT/post_processing_Z/WC_vars_ori.mat'
    # # mat = root_folder + 'AWDAT/processing/wc_data.mat'
    # post_folder = root_folder + 'AWDAT/post_processing_Z/'

    # root_folder = "W:/WASS/IC_WASS_AAT/5th_Drive_20220416-to-20221201/AA_2022-04-17_08-33-37_12Hz/"
    # # root_folder = 'W:/WASS/BLACK_SEA/BS_2011-10-04_15-30-00_12Hz/'
    # # root_folder = 'W:/WASS/YELLOW_SEA/YS_2018-10-06_03-00-00_15Hz/'
    # # root_folder = 'W:/WASS/IC_WASS_AAT/3rd_Drive_20211115-to-20220105/AA_2021-12-08_08-00-00_12Hz/'
    # # root_folder = 'W:/WASS/IC_WASS_AAT/2nd_Drive_20210426-to-20211108/AA_2021-04-26_09-56-05_12Hz/'
    # # root_folder = 'W:/WASS/IC_WASS_AAT/1st_Drive_20210314-to-20210413/AA_2021-03-20_10-00-04_12Hz/'
    # # root_folder = 'W:/WASS/IC_WASS_AAT/2nd_Drive_20210426-to-20211108/AA_2021-04-26_09-24-48_12Hz/'
    # # root_folder = 'Z:/AWDAT/DATA/'
    # display_image_folder = root_folder + 'undistorted'
    # image_folder = root_folder + 'undistorted'
    # mask = root_folder + 'AWDAT/pre_processing_Z/tracking_mask.png'
    # xyz_folder = root_folder + 'wassncplot'
    # mat = root_folder + 'AWDAT/processing/wc_data.mat'
    # post_folder = root_folder + 'AWDAT/post_processing/'

    # root_folder = 'W:/WASS/IC_WASS_AAT/4th_Drive_20220207-to-20220318/AA_2022-03-18_10-18-35_12Hz/'
    # root_folder = 'W:/WASS/IC_WASS_AAT/4th_Drive_20220207-to-20220318\AA_2022-03-18_10-48-52_12Hz/'
    # root_folder = 'W:/WASS/IC_WASS_AAT/3rd_Drive_20211115-to-20220105/AA_2021-11-23_10-39-04_12Hz/'
    # root_folder = 'W:/WASS/IC_WASS_AAT/3rd_Drive_20211115-to-20220105/AA_2021-11-23_10-08-27_12Hz/'
    # root_folder = 'W:/WASS/IC_WASS_AAT/5th_Drive_20220416-to-20221201/AA_2022-12-01_13-42-25_12Hz/'
    # root_folder = 'W:/WASS/IC_WASS_AAT/5th_Drive_20220416-to-20221201/AA_2022-06-14_10-09-27_12Hz/'
    # root_folder = 'W:/WASS/IC_WASS_AAT/5th_Drive_20220416-to-20221201/AA_2022-06-14_09-37-45_12Hz/'
    # root_folder = 'W:\WASS\IC_WASS_AAT/5th_Drive_20220416-to-20221201/AA_2022-06-14_09-08-34_12Hz/'
    # root_folder = 'W:\WASS\IC_WASS_AAT/3rd_Drive_20211115-to-20220105/AA_2021-12-08_07-00-00_12Hz/'
    # root_folder = 'W:\WASS\IC_WASS_AAT/4th_Drive_20220207-to-20220318/AA_2022-03-18_09-47-17_12Hz/'
    # root_folder = 'W:\WASS\IC_WASS_AAT/3rd_Drive_20211115-to-20220105/AA_2021-12-08_08-00-00_12Hz/'
    # root_folder = 'W:\WASS\IC_WASS_AAT/4th_Drive_20220207-to-20220318/AA_2022-02-15_09-48-02_12Hz/'
    # root_folder = 'W:\WASS\IC_WASS_AAT/4th_Drive_20220207-to-20220318/AA_2022-03-18_09-14-30_12Hz/'
    root_folder = 'W:\WASS\IC_WASS_AAT/5th_Drive_20220416-to-20221201/AA_2022-04-17_08-01-03_12Hz/'
    # peak phase speed of this acquisition (m/s, W_stat config block): sets
    # L_p = 2*pi*cp^2/g for the S_wf elevation lines; None = the lines are not drawn
    cp = None
    L_p = None if cp is None else 2 * np.pi * cp ** 2 / 9.81
    display_image_folder = root_folder + 'undistorted'
    image_folder = root_folder + 'undistorted'
    mask = root_folder + 'AWDAT/pre_processing_Z/tracking_mask.png'
    xyz_folder = root_folder + 'wassncplot'
    mat = root_folder + 'AWDAT/processing_Z/wc_data.mat'
    # mat = root_folder + 'AWDAT/post_processing_Z/WC_vars_all_foam_reattached.mat'
    # mat = root_folder + 'AWDAT/post_processing_Z/WC_overlap_separated.mat'
    post_folder = root_folder + 'AWDAT/post_processing_Z/'

    viewer = WhitecapViewer(root, display_image_folder, mat, image_folder, mask, xyz_folder, post_folder, L_p=L_p)
    root.mainloop()


if __name__ == "__main__":
    main()
