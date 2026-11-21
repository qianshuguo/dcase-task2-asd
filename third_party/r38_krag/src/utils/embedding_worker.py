"""
Worker module for multiprocessing audio embedding extraction.
This module must be at the top level (importable) for Python's multiprocessing to work on Windows.
"""

import sys
import os
import torch
import numpy as np
import scipy.io.wavfile


def process_single_file(args_tuple):
    """
    Worker function to process a single audio file.
    This runs in a separate process and loads its own model instance.
    
    Args:
        args_tuple: Tuple of (file_path, domain, label, model_path, pipeline_dir, project_root)
        
    Returns:
        Tuple of (file_path, embedding_array, domain, label) or None if error
    """
    file_path, domain, label, model_path, pipeline_dir, project_root = args_tuple
    
    try:
        # Each worker sets up its environment and loads the model once (cached per process)
        if not hasattr(process_single_file, 'model'):
            # Set up sys.path for this worker process
            utils_path = os.path.join(pipeline_dir, 'utils')
            beats_path = os.path.join(project_root, 'beats')
            
            if utils_path not in sys.path:
                sys.path.insert(0, utils_path)
            if beats_path not in sys.path:
                sys.path.insert(0, beats_path)
            
            # Import required modules
            from BEATs import BEATs, BEATsConfig
            
            # Determine device (CPU for workers to avoid GPU conflicts)
            device = torch.device("cpu")
            
            # Load model
            checkpoint = torch.load(model_path, map_location=device)
            cfg = BEATsConfig(checkpoint['cfg'])
            model = BEATs(cfg)
            model.load_state_dict(checkpoint['model'])
            model.eval()
            model = model.to(device)
            
            # Cache in function attributes (persists per worker process)
            process_single_file.model = model
            process_single_file.device = device
        
        model = process_single_file.model
        device = process_single_file.device
        
        # Load audio file directly (avoid DataUtils which may have unpicklable components)
        sample_rate, audio_data = scipy.io.wavfile.read(file_path)
        
        if audio_data is None or len(audio_data) == 0:
            return None
        
        # Preprocess audio
        # Convert to float32 and normalize
        if audio_data.dtype == np.int16:
            audio_data = audio_data.astype(np.float32) / 32768.0
        elif audio_data.dtype == np.int32:
            audio_data = audio_data.astype(np.float32) / 2147483648.0
        
        # Handle stereo - convert to mono if needed
        if len(audio_data.shape) > 1:
            audio_data = np.mean(audio_data, axis=1)
        
        # Convert to torch tensor and add batch dimension
        audio_tensor = torch.from_numpy(audio_data).float().unsqueeze(0)
        
        # Extract embedding
        with torch.no_grad():
            audio_tensor = audio_tensor.to(device)
            padding_mask = torch.zeros(audio_tensor.shape, dtype=torch.bool).to(device)
            embedding = model.extract_features(audio_tensor, padding_mask=padding_mask)[0]
            embedding_pooled = embedding.mean(dim=1).squeeze(0)
            embedding_array = embedding_pooled.cpu().numpy()
        
        return (file_path, embedding_array, domain, label)
        
    except Exception as e:
        print(f"  Error processing {file_path}: {e}")
        import traceback
        traceback.print_exc()
        return None
