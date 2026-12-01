import torch
import matplotlib.pyplot as plt
import numpy as np
import nibabel as nib
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable
import plotly.graph_objects as go
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
import torch.nn.functional as F
import glob
import pickle
from skimage.metrics import normalized_mutual_information, hausdorff_distance
from scipy.spatial.distance import directed_hausdorff
from mpl_toolkits.axes_grid1 import make_axes_locatable

# UNet Model
class UNet(nn.Module):
    def __init__(self, in_channels=2, out_channels=3):
        super(UNet, self).__init__()
        self.encoder = nn.Sequential(
            nn.Conv3d(in_channels, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv3d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool3d(kernel_size=2, stride=2)
        )
        self.decoder = nn.Sequential(
            nn.ConvTranspose3d(64, 32, kernel_size=2, stride=2),
            nn.ReLU(inplace=True),
            nn.Conv3d(32, out_channels, kernel_size=3, padding=1)
        )

    def forward(self, x):
        #print(f"UNet input shape: {x.shape}")
        encode = self.encoder(x)
        decode = self.decoder(encode)
        return decode

# New V-Net Model
class VNet(nn.Module):
    def __init__(self, in_channels=2, out_channels=3):
        super(VNet, self).__init__()
        self.encoder = nn.ModuleList([
            self.conv_block(in_channels, 16),
            self.conv_block(16, 32),
            self.conv_block(32, 64),
            self.conv_block(64, 128)
        ])
        self.bridge = self.conv_block(128, 256)
        self.decoder = nn.ModuleList([
            self.conv_block(256 + 128, 128),
            self.conv_block(128 + 64, 64),
            self.conv_block(64 + 32, 32),
            self.conv_block(32 + 16, 16)
        ])
        self.final_conv = nn.Conv3d(16, out_channels, kernel_size=1)

    def conv_block(self, in_channels, out_channels):
        return nn.Sequential(
            nn.Conv3d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm3d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv3d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm3d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        skip_connections = []
        for encoder_layer in self.encoder:
            x = encoder_layer(x)
            skip_connections.append(x)
            x = F.max_pool3d(x, kernel_size=2, stride=2)

        x = self.bridge(x)

        for i, decoder_layer in enumerate(self.decoder):
            x = F.interpolate(x, scale_factor=2, mode='trilinear', align_corners=False)
            x = torch.cat([x, skip_connections[-i-1]], dim=1)
            x = decoder_layer(x)

        x = self.final_conv(x)
        return x
    
# Spatial Transformation
class SpatialTransformation(nn.Module):
    def __init__(self, use_gpu=False):
        super(SpatialTransformation, self).__init__()
        self.use_gpu = use_gpu

    def meshgrid(self, depth, height, width):
        d_t = torch.linspace(-1, 1, depth).view(-1, 1, 1).repeat(1, height, width)
        y_t = torch.linspace(-1, 1, height).view(1, -1, 1).repeat(depth, 1, width)
        x_t = torch.linspace(-1, 1, width).view(1, 1, -1).repeat(depth, height, 1)
        if self.use_gpu:
            d_t, y_t, x_t = d_t.cuda(), y_t.cuda(), x_t.cuda()
        return d_t, y_t, x_t

    def forward(self, moving_image, deformation_matrix):
        depth, height, width = moving_image.shape[2], moving_image.shape[3], moving_image.shape[4]
        d_t, y_t, x_t = self.meshgrid(depth, height, width)
        d_t, y_t, x_t = d_t.unsqueeze(0), y_t.unsqueeze(0), x_t.unsqueeze(0)

        deformation_matrix = deformation_matrix.permute(0, 2, 3, 4, 1)
        d_new = d_t + deformation_matrix[..., 0]
        y_new = y_t + deformation_matrix[..., 1]
        x_new = x_t + deformation_matrix[..., 2]

        grid = torch.stack([x_new, y_new, d_new], dim=-1)
        registered_image = F.grid_sample(moving_image, grid, mode='bilinear', padding_mode='border', align_corners=True)
        return registered_image
    
class VoxelMorph3d(nn.Module):
    def __init__(self, in_channels=2, use_gpu=False):
        super(VoxelMorph3d, self).__init__()
        self.unet = UNet(in_channels=in_channels)
        self.spatial_transform = SpatialTransformation(use_gpu)

    def forward(self, moving_image, fixed_image):
        if moving_image.ndim == 4:  # Add channel dimension if missing
            moving_image = moving_image.unsqueeze(1)
        if fixed_image.ndim == 4:  # Add channel dimension if missing
            fixed_image = fixed_image.unsqueeze(1)
        x = torch.cat([moving_image, fixed_image], dim=1)
        #print(f"VoxelMorph input concatenated shape: {x.shape}")
        deformation_matrix = self.unet(x)
        #print(f"Deformation matrix shape: {deformation_matrix.shape}")
        registered_image = self.spatial_transform(moving_image, deformation_matrix)
        #print(f"Registered image shape: {registered_image.shape}")
        return registered_image, deformation_matrix
    
class BrainTumorDataset(Dataset):
    def __init__(self, data, image_type):
        self.data = data
        self.image_type = image_type
        self.patients = list(data.keys())
        #print(f"Dataset initialized with {len(self.patients)} patients.")

    def __len__(self):
        return len(self.patients)

    def __getitem__(self, idx):
        patient_id = self.patients[idx]
        patient_data = self.data[patient_id]
        image = patient_data[self.image_type]
        if image.ndim == 3:  # Add channel dimension if it's missing
            image = image[np.newaxis, ...]
        #print(f"Patient {patient_id} - Image shape: {image.shape}")
        return image, image

def calculate_metrics(registered_image, fixed_image):
    with torch.no_grad():  # Disable gradient computation
        mse = nn.MSELoss()(registered_image, fixed_image).item()
        dsc = dice_coefficient(registered_image > 0.5, fixed_image > 0.5).item()
        
    # Detach tensors and convert to NumPy arrays
    registered_np = registered_image.detach().cpu().numpy()
    fixed_np = fixed_image.detach().cpu().numpy()
    
    mi = normalized_mutual_information(registered_np, fixed_np)
    return mse, dsc, mi

def dice_coefficient(pred, target):
    smooth = 1e-5
    pred_flat = pred.view(-1)
    target_flat = target.view(-1)
    intersection = (pred_flat * target_flat).sum()
    return (2.0 * intersection + smooth) / (pred_flat.sum() + target_flat.sum() + smooth)

def load_and_preprocess_image(file_path, target_size=(128, 128, 128)):
    img = nib.load(file_path).get_fdata()
    img = torch.tensor(img, dtype=torch.float32)
    img = torch.nn.functional.interpolate(img.unsqueeze(0).unsqueeze(0), 
                                          size=target_size, 
                                          mode='trilinear', 
                                          align_corners=False).squeeze()
    img = (img - img.mean()) / img.std()
    return img.unsqueeze(0).unsqueeze(0)  # Add batch and channel dimensions """

""" def load_and_preprocess_image(file, target_size=(128, 128, 128)):
    if isinstance(file, str):
        img = nib.load(file).get_fdata()
    elif hasattr(file, 'read'):
        file_bytes = file.read()
        img = nib.load(io.BytesIO(file_bytes)).get_fdata()
    else:
        raise TypeError("Expected str, bytes or os.PathLike object, or an UploadedFile object")

    img = torch.tensor(img, dtype=torch.float32)
    img = torch.nn.functional.interpolate(img.unsqueeze(0).unsqueeze(0),
                                          size=target_size,
                                          mode='trilinear',
                                          align_corners=False).squeeze()
    img = (img - img.mean()) / img.std()
    return img.unsqueeze(0).unsqueeze(0)  # Add batch and channel dimensions """


def old_visualize_results(moving_image, fixed_image, warped_image, deformation_field):
    fig, axes = plt.subplots(4, 3, figsize=(20, 25))
    slice_types = ['Axial', 'Coronal', 'Sagittal']
    images = [fixed_image, moving_image, warped_image]
    titles = ['Fixed Image', 'Moving Image', 'Warped Image']
    
    for row, image in enumerate(images):
        for col, slice_type in enumerate(slice_types):
            if slice_type == 'Axial':
                slice_idx = image.shape[2] // 2
                img_slice = image[0, 0, slice_idx, :, :]
            elif slice_type == 'Coronal':
                slice_idx = image.shape[3] // 2
                img_slice = image[0, 0, :, slice_idx, :]
            else:  # Sagittal
                slice_idx = image.shape[4] // 2
                img_slice = image[0, 0, :, :, slice_idx]
            
            axes[row, col].imshow(img_slice.detach().cpu().numpy(), cmap='gray')
            axes[row, col].set_title(f'{titles[row]}: {slice_type}')
            axes[row, col].axis('off')
    
    # Visualize deformation field
    for col, slice_type in enumerate(slice_types):
        if slice_type == 'Axial':
            slice_idx = deformation_field.shape[2] // 2
            u = deformation_field[0, 1, slice_idx, :, :].detach().cpu().numpy()
            v = deformation_field[0, 2, slice_idx, :, :].detach().cpu().numpy()
            bg_slice = fixed_image[0, 0, slice_idx, :, :].detach().cpu().numpy()
        elif slice_type == 'Coronal':
            slice_idx = deformation_field.shape[3] // 2
            u = deformation_field[0, 0, :, slice_idx, :].detach().cpu().numpy()
            v = deformation_field[0, 2, :, slice_idx, :].detach().cpu().numpy()
            bg_slice = fixed_image[0, 0, :, slice_idx, :].detach().cpu().numpy()
        else:  # Sagittal
            slice_idx = deformation_field.shape[4] // 2
            u = deformation_field[0, 0, :, :, slice_idx].detach().cpu().numpy()
            v = deformation_field[0, 1, :, :, slice_idx].detach().cpu().numpy()
            bg_slice = fixed_image[0, 0, :, :, slice_idx].detach().cpu().numpy()
        
        axes[3, col].imshow(bg_slice, cmap='gray')
        axes[3, col].quiver(u, v, color='yellow')
        axes[3, col].set_title(f'Deformation Field: {slice_type}')
        axes[3, col].axis('off')
    
    plt.tight_layout()
    plt.show()
def visualize_results(moving_image, fixed_image, warped_image, deformation_field):
    fig, axes = plt.subplots(4, 3, figsize=(20, 25))
    slice_types = ['Axial', 'Coronal', 'Sagittal']
    images = [fixed_image, moving_image, warped_image]
    titles = ['Fixed Image', 'Moving Image', 'Warped Image']

    for row, image in enumerate(images):
        for col, slice_type in enumerate(slice_types):
            if slice_type == 'Axial':
                slice_idx = image.shape[2] // 2
                img_slice = image[0, 0, slice_idx, :, :]
            elif slice_type == 'Coronal':
                slice_idx = image.shape[3] // 2
                img_slice = image[0, 0, :, slice_idx, :]
            else:  # Sagittal
                slice_idx = image.shape[4] // 2
                img_slice = image[0, 0, :, :, slice_idx]

            axes[row, col].imshow(img_slice.detach().cpu().numpy(), cmap='gray')
            axes[row, col].set_title(f'{titles[row]}: {slice_type}')
            axes[row, col].axis('off')

    # Visualize deformation field
    for col, slice_type in enumerate(slice_types):
        if slice_type == 'Axial':
            slice_idx = deformation_field.shape[2] // 2
            u = deformation_field[0, 1, slice_idx, :, :].detach().cpu().numpy()
            v = deformation_field[0, 2, slice_idx, :, :].detach().cpu().numpy()
            bg_slice = fixed_image[0, 0, slice_idx, :, :].detach().cpu().numpy()
        elif slice_type == 'Coronal':
            slice_idx = deformation_field.shape[3] // 2
            u = deformation_field[0, 0, :, slice_idx, :].detach().cpu().numpy()
            v = deformation_field[0, 2, :, slice_idx, :].detach().cpu().numpy()
            bg_slice = fixed_image[0, 0, :, slice_idx, :].detach().cpu().numpy()
        else:  # Sagittal
            slice_idx = deformation_field.shape[4] // 2
            u = deformation_field[0, 0, :, :, slice_idx].detach().cpu().numpy()
            v = deformation_field[0, 1, :, :, slice_idx].detach().cpu().numpy()
            bg_slice = fixed_image[0, 0, :, :, slice_idx].detach().cpu().numpy()

        axes[3, col].imshow(bg_slice, cmap='gray')
        axes[3, col].quiver(u, v, color='yellow')
        axes[3, col].set_title(f'Deformation Field: {slice_type}')
        axes[3, col].axis('off')

    plt.tight_layout()
    return fig

def old_plot_deformation_grid(deformation, spacing=5, scale_factor=1500):
    fig, axes = plt.subplots(1, 3, figsize=(20, 6))
    slice_types = ['Axial', 'Coronal', 'Sagittal']
    
    for col, slice_type in enumerate(slice_types):
        deformation_field = deformation.squeeze(0).cpu().numpy()
        if slice_type == 'Axial':
            slice_idx = deformation_field.shape[1] // 2
            x, y = np.meshgrid(np.arange(0, deformation_field.shape[3], spacing),
                               np.arange(0, deformation_field.shape[2], spacing))
            x_deformed = x + scale_factor * deformation_field[0, slice_idx, ::spacing, ::spacing]
            y_deformed = y + scale_factor * deformation_field[1, slice_idx, ::spacing, ::spacing]
        elif slice_type == 'Coronal':
            slice_idx = deformation_field.shape[2] // 2
            x, y = np.meshgrid(np.arange(0, deformation_field.shape[3], spacing),
                               np.arange(0, deformation_field.shape[1], spacing))
            x_deformed = x + scale_factor * deformation_field[0, ::spacing, slice_idx, ::spacing]
            y_deformed = y + scale_factor * deformation_field[2, ::spacing, slice_idx, ::spacing]
        else:  # Sagittal
            slice_idx = deformation_field.shape[3] // 2
            x, y = np.meshgrid(np.arange(0, deformation_field.shape[2], spacing),
                               np.arange(0, deformation_field.shape[1], spacing))
            x_deformed = x + scale_factor * deformation_field[1, ::spacing, ::spacing, slice_idx]
            y_deformed = y + scale_factor * deformation_field[2, ::spacing, ::spacing, slice_idx]
        
        axes[col].plot(x_deformed, y_deformed, 'b')
        axes[col].plot(x_deformed.T, y_deformed.T, 'b')
        axes[col].set_title(f'Deformation Grid ({slice_type})')
        axes[col].invert_yaxis()
    
    plt.tight_layout()
    plt.show()
def plot_deformation_grid(deformation, spacing=5, scale_factor=1500):
    fig, axes = plt.subplots(1, 3, figsize=(20, 6))
    slice_types = ['Axial', 'Coronal', 'Sagittal']

    for col, slice_type in enumerate(slice_types):
        deformation_field = deformation.squeeze(0).cpu().numpy()
        if slice_type == 'Axial':
            slice_idx = deformation_field.shape[1] // 2
            x, y = np.meshgrid(np.arange(0, deformation_field.shape[3], spacing),
                               np.arange(0, deformation_field.shape[2], spacing))
            x_deformed = x + scale_factor * deformation_field[0, slice_idx, ::spacing, ::spacing]
            y_deformed = y + scale_factor * deformation_field[1, slice_idx, ::spacing, ::spacing]
        elif slice_type == 'Coronal':
            slice_idx = deformation_field.shape[2] // 2
            x, y = np.meshgrid(np.arange(0, deformation_field.shape[3], spacing),
                               np.arange(0, deformation_field.shape[1], spacing))
            x_deformed = x + scale_factor * deformation_field[0, ::spacing, slice_idx, ::spacing]
            y_deformed = y + scale_factor * deformation_field[2, ::spacing, slice_idx, ::spacing]
        else:  # Sagittal
            slice_idx = deformation_field.shape[3] // 2
            x, y = np.meshgrid(np.arange(0, deformation_field.shape[2], spacing),
                               np.arange(0, deformation_field.shape[1], spacing))
            x_deformed = x + scale_factor * deformation_field[1, ::spacing, ::spacing, slice_idx]
            y_deformed = y + scale_factor * deformation_field[2, ::spacing, ::spacing, slice_idx]

        axes[col].plot(x_deformed, y_deformed, 'b')
        axes[col].plot(x_deformed.T, y_deformed.T, 'b')
        axes[col].set_title(f'Deformation Grid ({slice_type})')
        axes[col].invert_yaxis()

    plt.tight_layout()
    return fig

def old_plot_streamlines(deformation, density=2):
    fig, axes = plt.subplots(1, 3, figsize=(20, 7))  # Increase the height of the streamlines plots
    slice_types = ['Axial', 'Coronal', 'Sagittal']
    
    for col, slice_type in enumerate(slice_types):
        deformation_field = deformation.squeeze(0).cpu().numpy()
        if slice_type == 'Axial':
            slice_idx = deformation_field.shape[1] // 2
            u = deformation_field[1, slice_idx, :, :]
            v = deformation_field[2, slice_idx, :, :]
        elif slice_type == 'Coronal':
            slice_idx = deformation_field.shape[2] // 2
            u = deformation_field[0, :, slice_idx, :]
            v = deformation_field[2, :, slice_idx, :]
        else:  # Sagittal
            slice_idx = deformation_field.shape[3] // 2
            u = deformation_field[0, :, :, slice_idx]
            v = deformation_field[1, :, :, slice_idx]
        
        magnitude = np.sqrt(u**2 + v**2)
        stream = axes[col].streamplot(np.arange(u.shape[1]), np.arange(u.shape[0]), 
                                      u, v, color=magnitude, linewidth=1, density=density, 
                                      cmap='hot', norm=Normalize(vmin=0, vmax=magnitude.max()))
        axes[col].set_title(f'Streamlines ({slice_type})')
        axes[col].invert_yaxis()
    
    # Create a new figure for the colorbar
    fig.subplots_adjust(bottom=0.15)
    cbar_ax = fig.add_axes([0.15, 0.05, 0.7, 0.03])
    fig.colorbar(ScalarMappable(norm=Normalize(vmin=0, vmax=magnitude.max()), cmap='hot'), 
                 cax=cbar_ax, orientation='horizontal')
    
    plt.show()
def plot_streamlines(deformation, density=2):
    fig, axes = plt.subplots(1, 3, figsize=(20, 7))  # Increase the height of the streamlines plots
    slice_types = ['Axial', 'Coronal', 'Sagittal']

    for col, slice_type in enumerate(slice_types):
        deformation_field = deformation.squeeze(0).cpu().numpy()
        if slice_type == 'Axial':
            slice_idx = deformation_field.shape[1] // 2
            u = deformation_field[1, slice_idx, :, :]
            v = deformation_field[2, slice_idx, :, :]
        elif slice_type == 'Coronal':
            slice_idx = deformation_field.shape[2] // 2
            u = deformation_field[0, :, slice_idx, :]
            v = deformation_field[2, :, slice_idx, :]
        else:  # Sagittal
            slice_idx = deformation_field.shape[3] // 2
            u = deformation_field[0, :, :, slice_idx]
            v = deformation_field[1, :, :, slice_idx]

        magnitude = np.sqrt(u**2 + v**2)
        stream = axes[col].streamplot(np.arange(u.shape[1]), np.arange(u.shape[0]),
                                      u, v, color=magnitude, linewidth=1, density=density,
                                      cmap='hot', norm=Normalize(vmin=0, vmax=magnitude.max()))
        axes[col].set_title(f'Streamlines ({slice_type})')
        axes[col].invert_yaxis()

    # Create a new figure for the colorbar
    fig.subplots_adjust(bottom=0.15)
    cbar_ax = fig.add_axes([0.15, 0.05, 0.7, 0.03])
    fig.colorbar(ScalarMappable(norm=Normalize(vmin=0, vmax=magnitude.max()), cmap='hot'),
                 cax=cbar_ax, orientation='horizontal')

    plt.show()
    return fig

def old_plot_deformation_magnitude(deformation_field):
    fig, axes = plt.subplots(1, 3, figsize=(20, 6))
    slice_types = ['Axial', 'Coronal', 'Sagittal']
    
    for col, slice_type in enumerate(slice_types):
        if slice_type == 'Axial':
            slice_idx = deformation_field.shape[2] // 2
            deform_x = deformation_field[0, 0, slice_idx, :, :].cpu().numpy()
            deform_y = deformation_field[0, 1, slice_idx, :, :].cpu().numpy()
            deform_z = deformation_field[0, 2, slice_idx, :, :].cpu().numpy()
        elif slice_type == 'Coronal':
            slice_idx = deformation_field.shape[3] // 2
            deform_x = deformation_field[0, 0, :, slice_idx, :].cpu().numpy()
            deform_y = deformation_field[0, 1, :, slice_idx, :].cpu().numpy()
            deform_z = deformation_field[0, 2, :, slice_idx, :].cpu().numpy()
        else:  # Sagittal
            slice_idx = deformation_field.shape[4] // 2
            deform_x = deformation_field[0, 0, :, :, slice_idx].cpu().numpy()
            deform_y = deformation_field[0, 1, :, :, slice_idx].cpu().numpy()
            deform_z = deformation_field[0, 2, :, :, slice_idx].cpu().numpy()
        
        magnitude = np.sqrt(deform_x**2 + deform_y**2 + deform_z**2)
        
        im = axes[col].imshow(magnitude, cmap='hot')
        axes[col].set_title(f'Deformation Magnitude ({slice_type})')
        axes[col].axis('off')
        
        divider = make_axes_locatable(axes[col])
        cax = divider.append_axes("right", size="5%", pad=0.05)
        plt.colorbar(im, cax=cax)
    
    plt.tight_layout()
    plt.show()
def plot_deformation_magnitude(deformation_field):
    fig, axes = plt.subplots(1, 3, figsize=(20, 6))
    slice_types = ['Axial', 'Coronal', 'Sagittal']

    for col, slice_type in enumerate(slice_types):
        if slice_type == 'Axial':
            slice_idx = deformation_field.shape[2] // 2
            deform_x = deformation_field[0, 0, slice_idx, :, :].cpu().numpy()
            deform_y = deformation_field[0, 1, slice_idx, :, :].cpu().numpy()
            deform_z = deformation_field[0, 2, slice_idx, :, :].cpu().numpy()
        elif slice_type == 'Coronal':
            slice_idx = deformation_field.shape[3] // 2
            deform_x = deformation_field[0, 0, :, slice_idx, :].cpu().numpy()
            deform_y = deformation_field[0, 1, :, slice_idx, :].cpu().numpy()
            deform_z = deformation_field[0, 2, :, slice_idx, :].cpu().numpy()
        else:  # Sagittal
            slice_idx = deformation_field.shape[4] // 2
            deform_x = deformation_field[0, 0, :, :, slice_idx].cpu().numpy()
            deform_y = deformation_field[0, 1, :, :, slice_idx].cpu().numpy()
            deform_z = deformation_field[0, 2, :, :, slice_idx].cpu().numpy()

        magnitude = np.sqrt(deform_x**2 + deform_y**2 + deform_z**2)

        im = axes[col].imshow(magnitude, cmap='hot')
        axes[col].set_title(f'Deformation Magnitude ({slice_type})')
        axes[col].axis('off')

        divider = make_axes_locatable(axes[col])
        cax = divider.append_axes("right", size="5%", pad=0.05)
        plt.colorbar(im, cax=cax)

    plt.tight_layout()
    return fig

def old_plot_interactive_surface(deformation, step=4, clip_val=None, width=1000, height=800):
    slice_types = ['Axial', 'Coronal', 'Sagittal']
    
    for slice_type in slice_types:
        deformation_field = deformation.squeeze(0).cpu().numpy()
        if slice_type == 'Axial':
            slice_idx = deformation_field.shape[1] // 2
            deform_x, deform_y = deformation_field[1, slice_idx, ::step, ::step], deformation_field[2, slice_idx, ::step, ::step]
            x_range, y_range = np.arange(0, deformation_field.shape[3], step), np.arange(0, deformation_field.shape[2], step)
        elif slice_type == 'Coronal':
            slice_idx = deformation_field.shape[2] // 2
            deform_x, deform_y = deformation_field[0, ::step, slice_idx, ::step], deformation_field[2, ::step, slice_idx, ::step]
            x_range, y_range = np.arange(0, deformation_field.shape[3], step), np.arange(0, deformation_field.shape[1], step)
        else:  # Sagittal
            slice_idx = deformation_field.shape[3] // 2
            deform_x, deform_y = deformation_field[0, ::step, ::step, slice_idx], deformation_field[1, ::step, ::step, slice_idx]
            x_range, y_range = np.arange(0, deformation_field.shape[2], step), np.arange(0, deformation_field.shape[1], step)
        
        magnitude = np.sqrt(deform_x**2 + deform_y**2)
        if clip_val:
            magnitude = np.clip(magnitude, 0, clip_val)
        
        X, Y = np.meshgrid(x_range, y_range)
        
        fig = go.Figure(data=[go.Surface(z=magnitude, x=X, y=Y, colorscale='Viridis')])
        
        fig.update_layout(
            title=f'Interactive 3D Surface Plot of Deformation Magnitude ({slice_type})',
            width=width,
            height=height,
            scene=dict(
                xaxis_title='X',
                yaxis_title='Y',
                zaxis_title='Magnitude',
                aspectratio=dict(x=1, y=1, z=0.5),
            )
        )
        
        fig.show()
def fig_plot_interactive_surface(deformation, step=4, clip_val=None, width=1000, height=800):
    slice_types = ['Axial', 'Coronal', 'Sagittal']

    for slice_type in slice_types:
        deformation_field = deformation.squeeze(0).cpu().numpy()
        if slice_type == 'Axial':
            slice_idx = deformation_field.shape[1] // 2
            deform_x, deform_y = deformation_field[1, slice_idx, ::step, ::step], deformation_field[2, slice_idx, ::step, ::step]
            x_range, y_range = np.arange(0, deformation_field.shape[3], step), np.arange(0, deformation_field.shape[2], step)
        elif slice_type == 'Coronal':
            slice_idx = deformation_field.shape[2] // 2
            deform_x, deform_y = deformation_field[0, ::step, slice_idx, ::step], deformation_field[2, ::step, slice_idx, ::step]
            x_range, y_range = np.arange(0, deformation_field.shape[3], step), np.arange(0, deformation_field.shape[1], step)
        else:  # Sagittal
            slice_idx = deformation_field.shape[3] // 2
            deform_x, deform_y = deformation_field[0, ::step, ::step, slice_idx], deformation_field[1, ::step, ::step, slice_idx]
            x_range, y_range = np.arange(0, deformation_field.shape[2], step), np.arange(0, deformation_field.shape[1], step)

        magnitude = np.sqrt(deform_x**2 + deform_y**2)
        if clip_val:
            magnitude = np.clip(magnitude, 0, clip_val)

        X, Y = np.meshgrid(x_range, y_range)

        fig = go.Figure(data=[go.Surface(z=magnitude, x=X, y=Y, colorscale='Viridis')])

        fig.update_layout(
            title=f'Interactive 3D Surface Plot of Deformation Magnitude ({slice_type})',
            width=width,
            height=height,
            scene=dict(
                xaxis_title='X',
                yaxis_title='Y',
                zaxis_title='Magnitude',
                aspectratio=dict(x=1, y=1, z=0.5),
            )
        )

        fig.show()
        return fig
    
import plotly.graph_objects as go
import numpy as np
import os

def plot_interactive_surface(deformation,patient_id, step=4, clip_val=None, width=1000, height=800):
    slice_types = ['Axial', 'Coronal', 'Sagittal']
    html_files = {}

    deformation_field = deformation.squeeze(0).cpu().numpy()
    
    for slice_type in slice_types:
        if slice_type == 'Axial':
            slice_idx = deformation_field.shape[1] // 2
            deform_x, deform_y = deformation_field[1, slice_idx, ::step, ::step], deformation_field[2, slice_idx, ::step, ::step]
            x_range, y_range = np.arange(0, deformation_field.shape[3], step), np.arange(0, deformation_field.shape[2], step)
        elif slice_type == 'Coronal':
            slice_idx = deformation_field.shape[2] // 2
            deform_x, deform_y = deformation_field[0, ::step, slice_idx, ::step], deformation_field[2, ::step, slice_idx, ::step]
            x_range, y_range = np.arange(0, deformation_field.shape[3], step), np.arange(0, deformation_field.shape[1], step)
        else:  # Sagittal
            slice_idx = deformation_field.shape[3] // 2
            deform_x, deform_y = deformation_field[0, ::step, ::step, slice_idx], deformation_field[1, ::step, ::step, slice_idx]
            x_range, y_range = np.arange(0, deformation_field.shape[2], step), np.arange(0, deformation_field.shape[1], step)

        magnitude = np.sqrt(deform_x**2 + deform_y**2)
        if clip_val:
            magnitude = np.clip(magnitude, 0, clip_val)

        X, Y = np.meshgrid(x_range, y_range)

        fig = go.Figure(data=[go.Surface(z=magnitude, x=X, y=Y, colorscale='Viridis')])

        fig.update_layout(
            title=f'Interactive 3D Surface Plot of Deformation Magnitude ({slice_type})',
            width=width,
            height=height,
            scene=dict(
                xaxis_title='X',
                yaxis_title='Y',
                zaxis_title='Magnitude',
                aspectratio=dict(x=1, y=1, z=0.5),
            )
        )

        # Save each plot as an HTML file
        html_filename = 'plots/'+f"{patient_id}_{slice_type.lower()}.html"
        fig.write_html(html_filename)
        html_files[slice_type] = html_filename
    
    return html_files
        
def test_specific_image_pair(fixed_image_path, moving_image_path, model_path):
    # Load the trained model
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = VoxelMorph3d(in_channels=2, use_gpu=torch.cuda.is_available()).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    # Load and preprocess images
    fixed_image = load_and_preprocess_image(fixed_image_path).to(device)
    moving_image = load_and_preprocess_image(moving_image_path).to(device)

    with torch.no_grad():
        # Perform registration
        warped_image, deformation_field = model(moving_image, fixed_image)

        # Calculate metrics
        mse, dice, nmi = calculate_metrics(warped_image, fixed_image)

        print(f"Registration Metrics:")
        print(f"MSE = {mse:.4f}")
        print(f"Dice Coefficient = {dice:.4f}")
        print(f"Normalized Mutual Information = {nmi:.4f}")

        # Visualize results
        visualize_results(moving_image, fixed_image, warped_image, deformation_field)
        plot_deformation_grid(deformation_field)
        plot_streamlines(deformation_field)
        plot_deformation_magnitude(deformation_field)
        plot_interactive_surface(deformation_field)