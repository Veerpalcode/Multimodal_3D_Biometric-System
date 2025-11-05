


from google.colab import drive
drive.mount('/content/drive')

import os
import gzip
import numpy as np
from scipy.ndimage import median_filter, gaussian_filter
from scipy.interpolate import griddata
import matplotlib.pyplot as plt
import logging
logging.basicConfig(level=logging.DEBUG)


def absload(file):
    """Loads .abs.gz file and extracts X, Y, Z arrays."""
    try:
        lines = file.readlines()
        num_rows = int(lines[0].strip().split()[0])
        num_columns = int(lines[1].strip().split()[0])

        x_data = np.array(list(map(float, lines[4].strip().split())))
        y_data = np.array(list(map(float, lines[5].strip().split())))
        z_data = np.array(list(map(float, lines[6].strip().split())))

        x_data = x_data.reshape((num_rows, num_columns))
        y_data = y_data.reshape((num_rows, num_columns))
        z_data = z_data.reshape((num_rows, num_columns))

        return num_rows, num_columns, x_data, y_data, z_data
    except Exception as e:
        raise RuntimeError(f"Error loading .abs.gz file: {e}")

def inxrange(val, nose_x):
    return 90 + nose_x <= val <= 160 + nose_x

def inyrange(val, nose_y):
    return -25 + nose_y <= val <= 50 + nose_y

def plot_3d_face_ear(X, Y, Z, title="3D Face", save_path=None):
    """Visualizes the 3D face"""
    fig = plt.figure(figsize=(8, 6))
    ax = fig.add_subplot(111, projection='3d')
    ax.scatter(X, Y, Z, c=Z, cmap='viridis', s=2)
    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_zlabel('Z')
    ax.set_title(title)
    ax.view_init(elev=90, azim=270)
    ax.axis('off')
    if save_path:
        plt.savefig(save_path)
    plt.show()


# Main class

class ProcessAbsFilesEar:
    def __init__(self, dataset_dir, output_folder=None, batch_size=10):
        self.dataset_dir = dataset_dir
        self.output_folder = output_folder
        self.batch_size = batch_size
        self.files = [os.path.join(dataset_dir, fname) for fname in os.listdir(dataset_dir) if fname.endswith('.abs.gz')]

    def process_file(self, abs_file_path):
        try:
            file_name = os.path.basename(abs_file_path)
            file_base = file_name.replace('.abs.gz', '')

            with gzip.open(abs_file_path, 'rt') as file:
                _, _, X, Y, Z = absload(file)

            X, Y, Z = X.flatten(), Y.flatten(), np.abs(Z.flatten())
            mask = (X != -999999) & (Y != -999999) & (Z != -999999)
            X, Y, Z = X[mask], Y[mask], Z[mask]
            points = np.vstack((X, Y, Z)).T
            plot_3d_face_ear(X, Y, Z, title=f"Raw Ear - {file_name}")
            nose_idx = np.argmin(points[:, 0])
            nose_pt = points[nose_idx]

            cropped_points = np.array([
                pt for pt in points
                if inxrange(pt[0], nose_pt[0]) and inyrange(pt[1], nose_pt[1])
            ])

            plot_3d_face_ear(cropped_points[:, 0], cropped_points[:, 1], cropped_points[:, 2], title=f"Cropped Ear - {file_name}")
            zz_despiked = median_filter(cropped_points[:, 2], size=3)
            xi = np.linspace(np.min(cropped_points[:, 0]), np.max(cropped_points[:, 0]), 100)
            yi = np.linspace(np.min(cropped_points[:, 1]), np.max(cropped_points[:, 1]), 100)
            xi, yi = np.meshgrid(xi, yi)

            zi = griddata(
                (cropped_points[:, 0], cropped_points[:, 1]),
                zz_despiked,
                (xi, yi),
                method='cubic'
            )

            if zi is None:
                print(f"Interpolation failed for {file_name}")
                return

            zi_denoised = gaussian_filter(zi, sigma=1)
            xx, yy = xi.flatten(), yi.flatten()
            zz = zi_denoised.flatten()
            clean_points = np.vstack((xx, yy, zz)).T

            plot_3d_face_ear(clean_points[:, 0], clean_points[:, 1], clean_points[:, 2], title=f"Cleaned Ear - {file_name}")
            # Save
            save_path = os.path.join(self.output_folder, f"{file_base}.npy")
            np.save(save_path, clean_points)
            logging.info(f"Saved cropped ear to {save_path}")

        except Exception as e:
            print(f"Error processing {abs_file_path}: {e}")

    def process(self):
        for i in range(0, len(self.files), self.batch_size):
            batch = self.files[i:i + self.batch_size]
            for abs_file_path in batch:
                self.process_file(abs_file_path)
            logging.info(f"Processed batch {i // self.batch_size + 1}/{len(self.files) // self.batch_size + 1}")

if __name__ == "__main__":
   dataset_dir="/content/drive/MyDrive/3d biometric Project/HID data F_ear Zip"
   output_folder="/content/drive/MyDrive/3d biometric Project/3D ear point clouds"
   processor= ProcessAbsFilesEar(dataset_dir,output_folder)
   processor.process()

import os
import gzip
import logging
from collections import defaultdict
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib import cm
import seaborn as sns
import open3d as o3d
from tqdm import tqdm
from sklearn.decomposition import PCA
from sklearn.cluster import DBSCAN
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.manifold import TSNE

logging.basicConfig(level=logging.DEBUG)


def absload(file):
    """Loads .abs.gz file and extracts X, Y, Z point cloud"""
    try:
        lines = file.readlines()
        num_rows = int(lines[0].strip().split()[0])
        num_columns = int(lines[1].strip().split()[0])
        x_data = np.array(list(map(float, lines[4].strip().split())))
        y_data = np.array(list(map(float, lines[5].strip().split())))
        z_data = np.array(list(map(float, lines[6].strip().split())))
        x_data = x_data.reshape((num_rows, num_columns))
        y_data = y_data.reshape((num_rows, num_columns))
        z_data = z_data.reshape((num_rows, num_columns))
        return num_rows, num_columns, x_data, y_data, z_data
    except Exception as e:
        logging.error(f"Error loading .abs.gz file: {e}")
        raise

def remove_spikes_and_fill_holes(X, Y, Z):
    """Improved method to remove spikes and fill holes in the 3D point cloud."""
    try:
        point_cloud = np.vstack((X, Y, Z)).T
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(point_cloud)
        cl, ind = pcd.remove_statistical_outlier(nb_neighbors=20, std_ratio=2.0)
        filtered_points = np.asarray(pcd.points)[ind]
        filtered_pcd = o3d.geometry.PointCloud()
        filtered_pcd.points = o3d.utility.Vector3dVector(filtered_points)
        filtered_pcd.estimate_normals(search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=0.1, max_nn=30))
        mesh, _ = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(filtered_pcd, depth=9)
        mesh_points = np.asarray(mesh.vertices)

        return mesh_points
    except Exception as e:
        logging.error(f"Error in spike removal and hole filling: {e}")
        raise
def crop_face(X, Y, Z):
    """Crops face region from point cloud based on nose position."""
    try:
        point_cloud = np.vstack((X, Y, Z)).T
        nose_ind = np.argmin(Z)
        nose_pt = point_cloud[nose_ind, :]

        mask_x = (X >= nose_pt[0] - 60) & (X <= nose_pt[0] + 60)
        mask_y = (Y >= nose_pt[1] - 80) & (Y <= nose_pt[1] + 80)
        mask = mask_x & mask_y
        cropped_points = point_cloud[mask]

        if len(cropped_points) == 0:
            logging.warning("No points found after cropping.")
            return X, Y, Z

        xx, yy, zz = cropped_points[:, 0], cropped_points[:, 1], cropped_points[:, 2]
        return xx, yy, zz
    except Exception as e:
        logging.error(f"Error in face cropping: {e}")
        raise
def plot_3d_face_ear(X, Y, Z, title="3D Face", save_path=None):
    """Visualizes the 3D face"""
    fig = plt.figure(figsize=(7, 5))
    ax = fig.add_subplot(111, projection='3d')
    ax.scatter(X, Y, Z, c=Z, cmap='viridis', s=2)
    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_zlabel('Z')
    ax.set_title(title)
    ax.view_init(elev=90, azim=270)
    ax.axis('off')
    if save_path:
        plt.savefig(save_path)
    plt.show()

class ProcessAbsFilesFace:
    def __init__(self, dataset_dir, output_folder, batch_size=10):
        self.dataset_dir = dataset_dir
        self.output_folder = output_folder
        self.batch_size = batch_size
        self.files = [os.path.join(dataset_dir, fname) for fname in os.listdir(dataset_dir) if fname.endswith('.abs.gz')]

    def process_file(self, abs_file_path):
        try:
            file_name = os.path.basename(abs_file_path)
            file_base = file_name.replace('.abs.gz', '')
            with gzip.open(abs_file_path, 'rt') as file:
                _, _, X, Y, Z = absload(file)
            X, Y, Z = X.flatten(), Y.flatten(), np.abs(Z.flatten())
            mask = (X != -999999) & (Y != -999999) & (Z != -999999)
            X, Y, Z = X[mask], Y[mask], Z[mask]
            plot_3d_face_ear(X, Y, Z, title=f"3D face Original- {file_name}")
            points = np.column_stack((X, Y, Z))
            points = normalize_points(points)
            X, Y, Z = points[:, 0], points[:, 1], points[:, 2]
            filled_points = remove_spikes_and_fill_holes(X, Y, Z)
            X_filled, Y_filled, Z_filled = filled_points[:, 0], filled_points[:, 1], filled_points[:, 2]
            X_crop, Y_crop, Z_crop = crop_face(X_filled, Y_filled, Z_filled)
            plot_3d_face_ear(X_crop, Y_crop, Z_crop, title=f"Cropped 3D face  - {file_name}")
            plot_3d_face_surface_clean(X_crop, Y_crop, Z_crop, title=f"Cropped 3D face  - {file_name}")
            cropped_points = np.vstack((X_crop, Y_crop, Z_crop)).T
            save_path = os.path.join(self.output_folder, f"{file_base}.npy")
            np.save(save_path, cropped_points)
            logging.info(f"Saved cropped face to {save_path}")

        except Exception as e:
            logging.error(f"Error processing file {abs_file_path}: {e}")


    def process(self):
        for i in range(0, len(self.files), self.batch_size):
            batch = self.files[i:i + self.batch_size]
            for abs_file_path in batch:
                self.process_file(abs_file_path)
            logging.info(f"Processed batch {i // self.batch_size + 1}/{len(self.files) // self.batch_size + 1}")

def plot_3d_face_surface_clean(X, Y, Z, title="3D Face Surface", save_path=None):

    mask = Z < np.percentile(Z, 85)
    X, Y, Z = X[mask], Y[mask], Z[mask]

    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection='3d')

    surf = ax.plot_trisurf(
        X, Y, Z,
        cmap='plasma',
        linewidth=0,
        antialiased=True,
        edgecolor='none'
    )

    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_zlabel('Z')
    ax.set_title(title)
    ax.view_init(elev=110, azim=230)
    ax.axis('off')
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight', pad_inches=0)
    plt.show()

def normalize_points(self, points):
        """Normalize the 3D points to have zero mean and unit variance."""
        centroid = np.mean(points, axis=0)
        points -= centroid
        scale = np.max(np.linalg.norm(points, axis=1))
        points /= scale
        return points

if __name__ == "__main__":

   dataset_dir="/content/drive/MyDrive/3d new biometric project/Face_Zip_fall2003range"
   output_folder="/content/drive/MyDrive/3d new biometric project/3D face point clouds"
   processor = ProcessAbsFilesFace(dataset_dir, output_folder)
   processor.process()