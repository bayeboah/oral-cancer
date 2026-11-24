import torch
import torch.nn.functional as F
import numpy as np
import cv2
from typing import Callable, Optional
import matplotlib.pyplot as plt

class GradCAMPlusPlus:
    """
    Grad-CAM++ for PyTorch models.
    """
    def __init__(self, model: torch.nn.Module, target_layer: torch.nn.Module, use_cuda: bool = False):
        self.model = model.eval()
        self.target_layer = target_layer
        self.device = torch.device("cuda" if use_cuda and torch.cuda.is_available() else "cpu")
        self.model.to(self.device)

        self.activations = None
        self.gradients = None
        self._register_hooks()

    def _register_hooks(self):
        def forward_hook(module, inp, out):
            self.activations = out.detach()

        def backward_hook(module, grad_in, grad_out):
            self.gradients = grad_out[0].detach()

        self.fwd_handle = self.target_layer.register_forward_hook(forward_hook)
        self.bwd_handle = self.target_layer.register_full_backward_hook(backward_hook)

    def clear_hooks(self):
        self.fwd_handle.remove()
        self.bwd_handle.remove()

    def _compute_cam(self, class_idx: int):
        A = self.activations
        grads = self.gradients
        B, K, H, W = A.shape

        grads_pow_2 = grads ** 2
        grads_pow_3 = grads_pow_2 * grads

        eps = 1e-8
        alpha_denom = 2.0 * grads_pow_2 + (A * grads_pow_3).sum(dim=(2,3), keepdim=True) + eps
        alpha_num = grads_pow_2
        alpha = alpha_num / alpha_denom
        
        positive_grads = F.relu(grads)
        weights = (alpha * positive_grads).sum(dim=(2,3))
        
        cam = torch.sum(weights.view(B, K, 1, 1) * A, dim=1)
        cam = F.relu(cam)

        cams = []
        for i in range(cam.shape[0]):
            single = cam[i].cpu().numpy()
            if single.max() - single.min() > 1e-6:
                single = (single - single.min()) / (single.max() - single.min())
            else:
                single = np.zeros_like(single)
            cams.append(single)
        cams = np.stack(cams, axis=0)
        return cams

    def generate(self, input_tensor: torch.Tensor, target_class: Optional[int] = None):
        self.model.zero_grad()
        x = input_tensor.to(self.device)
        x.requires_grad = True

        logits = self.model(x)
        probs = F.softmax(logits, dim=1)
        if target_class is None:
            target_class = torch.argmax(probs, dim=1)

        if isinstance(target_class, int):
            target_tensor = torch.zeros_like(probs)
            target_tensor[:, target_class] = 1.0
            score = (probs * target_tensor).sum()
        else:
            tc = torch.as_tensor(target_class, device=self.device)
            score = probs[range(probs.shape[0]), tc].sum()

        score.backward(retain_graph=False)

        if self.activations is None or self.gradients is None:
            raise RuntimeError("Hooks did not record activations/gradients.")

        cams = self._compute_cam(target_class)
        in_h, in_w = x.shape[2], x.shape[3]
        cams_resized = np.zeros((cams.shape[0], in_h, in_w), dtype=np.float32)
        for i in range(cams.shape[0]):
            cams_resized[i] = cv2.resize(cams[i], (in_w, in_h))
        return cams_resized, probs.detach().cpu().numpy()

    @staticmethod
    def overlay_cam_on_image(img_tensor: torch.Tensor, cam: np.ndarray, alpha=0.5):
        # Convert normalized PyTorch tensor [-1, 1] back to [0, 255] RGB
        img_np = img_tensor.cpu().numpy().transpose(1, 2, 0)
        img_np = (img_np * 0.5 + 0.5) * 255.0
        img_np = np.clip(img_np, 0, 255).astype(np.uint8)

        heatmap = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)
        heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
        overlay = np.uint8(heatmap * alpha + img_np * (1 - alpha))
        return overlay, img_np

def generate_integrated_gradients(model, image_tensor, target_class):
    """
    Computes Integrated Gradients using PyTorch Captum.
    """
    try:
        from captum.attr import IntegratedGradients
    except ImportError:
        print("Please install captum: pip install captum")
        return None

    target_class = int(target_class)
    ig = IntegratedGradients(model)
    
    # Require grad for the input tensor
    input_tensor = image_tensor.unsqueeze(0).requires_grad_()
    
    # Calculate integrated gradients
    attr_ig = ig.attribute(input_tensor, target=target_class, n_steps=50)
    
    # Convert attributes to numpy for visualization
    attr_ig_np = np.transpose(attr_ig.squeeze(0).cpu().detach().numpy(), (1, 2, 0))
    
    return attr_ig_np

def save_explanation_figure(model, image_tensor, label, class_names, save_path, device):
    """
    Generate and save both Grad-CAM++ and Integrated Gradients explanations.
    """
    target_layer = model.cnn_tcn
    gcampp = GradCAMPlusPlus(model, target_layer, use_cuda=(device.type=='cuda'))
    
    # Generate Grad-CAM++
    cams_resized, probs = gcampp.generate(image_tensor.unsqueeze(0), target_class=None)
    # int(): np.argmax returns np.int64, which captum's IntegratedGradients rejects
    # with "Target type <class 'numpy.int64'> is not valid". The exception was
    # propagating out of save_explanation_figure, so the whole figure was skipped.
    pred_class_idx = int(np.argmax(probs[0]))
    pred_class_name = class_names[pred_class_idx]
    true_class_name = class_names[int(label.item()) if hasattr(label, 'item') else int(label)]
    
    overlay, orig_img = GradCAMPlusPlus.overlay_cam_on_image(image_tensor, cams_resized[0], alpha=0.5)
    
    # Generate Integrated Gradients
    ig_attr = generate_integrated_gradients(model, image_tensor, target_class=pred_class_idx)
    
    # Plotting
    if ig_attr is not None:
        try:
            from captum.attr import visualization as viz
            fig, axs = plt.subplots(1, 3, figsize=(15, 5))
            
            # 1. Original
            axs[0].imshow(orig_img)
            axs[0].set_title(f"True: {true_class_name}\nPred: {pred_class_name} ({probs[0][pred_class_idx]:.2f})")
            axs[0].axis('off')
            
            # 2. Grad-CAM++
            axs[1].imshow(overlay)
            axs[1].set_title("Grad-CAM++ (Region Level)")
            axs[1].axis('off')
            
            # 3. Integrated Gradients
            # viz.visualize_image_attr generates its own figure, so we extract the image
            _ = viz.visualize_image_attr(
                ig_attr, 
                orig_img / 255.0, # Captum expects [0, 1] float
                method="blended_heat_map", 
                sign="positive", 
                show_colorbar=False, 
                title="Integrated Gradients (Pixel Level)",
                plt_fig_axis=(fig, axs[2]),
                use_pyplot=False
            )
            plt.savefig(save_path, bbox_inches='tight', dpi=300)
            plt.close(fig)
            
        except ImportError:
            pass # fallback below if captum viz fails
    else:
        # Fallback to just Grad-CAM if Captum isn't installed
        plt.figure(figsize=(10, 5))
        plt.subplot(1, 2, 1)
        plt.imshow(orig_img)
        plt.title(f"True: {true_class_name}\nPred: {pred_class_name} ({probs[0][pred_class_idx]:.2f})")
        plt.axis('off')
        
        plt.subplot(1, 2, 2)
        plt.imshow(overlay)
        plt.title("Grad-CAM++")
        plt.axis('off')
        
        plt.savefig(save_path, bbox_inches='tight', dpi=300)
        plt.close()
