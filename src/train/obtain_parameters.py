######
# Grid search:
######

import pickle
import os
import numpy as np
import torch
from lucent.util import set_seed

from tqdm import tqdm
import json
import logging
logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)

def median_corr(pred, true):
    # pred/true: (N, n_neurons)
    corrs = []
    pred_np = pred.detach().cpu().numpy()
    true_np = true.detach().cpu().numpy()
    for n in range(pred_np.shape[1]):
        r = np.corrcoef(pred_np[:, n], true_np[:, n])[1, 0]
        corrs.append(r)
    return float(np.nanmedian(corrs))

def predict_in_chunks(net, img_tensor, chunk_size=64):
    outs = []
    for i in range(0, img_tensor.shape[0], chunk_size):
        outs.append(net(img_tensor[i:i+chunk_size]).squeeze())
    return torch.cat(outs, dim=0)

def obtain_parameters(
        layers,
        learning_rates,
        smooth_weights,
        sparse_weights,
        weight_decays,
        seed,
        inceptionv1,
        Model,
        n_neurons,
        device,
        lr_decay_step,
        lr_decay_gamma,
        batch_size,
        train_data,
        img_data,
        grid_epochs,
        grid_save_epochs,
        smoothing_laplacian_loss,
        time,
        grid_filename, #if load pre-trained parameters
        use_grid_search=False,
        use_Optuna=False,
        use_CV=False,
        debug=False,
        fixed_layer=None,
        train_array_id = None,
        channel_mask = None,
        manual_parameter_json=None,
        optuna_storage=None,
    ):
    iter1_done = False
    if use_grid_search:

        logger.info('Starting grid search...')
        params = []
        val_corrs = [] #for average corrs across electrodes
        all_corrs = [] #for all corrs for each electrode

        if fixed_layer is not None and fixed_layer != "ALL":
            layers = [fixed_layer]
        
        if manual_parameter_json is not None:
            with open(manual_parameter_json, "r") as f:
                manual_parameter_json = json.load(f)
                manual_parameter_json = [param for array_params in manual_parameter_json.values() for param in array_params]
            total_combos = len(manual_parameter_json)
        else:
            total_combos = (
                len(layers)
                * len(learning_rates)
                * len(smooth_weights)
                * len(sparse_weights)
                * len(weight_decays)
            )
        
        logger.info(f"Total grid search combinations: {total_combos}")
        pbar = tqdm(total=total_combos)
        manual_index = 0

        for layer in layers:
            logger.info(f"Backbone: {layer}")
            for learning_rate in learning_rates:
                for smooth_weight in smooth_weights:
                    for sparse_weight in sparse_weights:
                        for weight_decay in weight_decays:

                            if manual_parameter_json is not None:
                                if manual_index < len(manual_parameter_json):
                                    param_dict = manual_parameter_json[manual_index]

                                    layer = param_dict["layer"]
                                    learning_rate = param_dict["learning_rate"]
                                    smooth_weight = param_dict["smooth_weight"]
                                    sparse_weight = param_dict["sparse_weight"]
                                    weight_decay = param_dict["weight_decay"]
                                    observed_corr = param_dict["score"]
                                else:
                                    # exit()
                                    break
                                manual_index += 1
                            else:
                                observed_corr = None
                            
                            logger.info(f"[{manual_index} - {observed_corr}]: Current settings: layer={layer}, lr={learning_rate}, smooth={smooth_weight}, sparse={sparse_weight}, wd={weight_decay}")
                            # if manual_index > 0:
                            #     continue

                            set_seed(seed)
                            if iter1_done:
                                del pretrained_model
                                del net
                                del criterion
                                del optimizer
                                del scheduler
                                
                            iter1_done = True

                            # model, wrapped in DataParallel and moved to 'device'
                            pretrained_model = inceptionv1(pretrained=True).to(device)
                            net = Model(pretrained_model,layer,n_neurons,device)
                            net.initialize()
                            if device.type == "cuda" and torch.cuda.device_count() > 1:
                                net = torch.nn.DataParallel(net)
                            net = net.to(device)

                            #check whther env supports multi GPU
                            model_core = net.module if hasattr(net, "module") else net

                            # loss function
                            criterion = torch.nn.MSELoss(reduction="mean")

                            # optimizer and lr scheduler
                            optimizer = torch.optim.Adam(
                                [model_core.w_s,model_core.w_f],
                                lr=learning_rate,
                                weight_decay=weight_decay)
                            scheduler = torch.optim.lr_scheduler.StepLR(
                                optimizer,
                                step_size=lr_decay_step,
                                gamma=lr_decay_gamma)

                            cum_time = 0.0
                            cum_time_data = 0.0
                            cum_loss = 0.0
                            optimizer.step()
                            for epoch in range(grid_epochs):
                                # adjust learning rate
                                scheduler.step()

                                if device.type == "cuda":
                                    torch.cuda.empty_cache()
                                elif device.type == "mps":
                                    torch.mps.empty_cache()

                                # get the inputs & wrap them in tensor
                                batch_idx = np.random.choice(np.linspace(0,train_data.shape[0]-1,train_data.shape[0]), 
                                                            size=batch_size,replace=False).astype('int')

                                neural_batch = torch.tensor(train_data[batch_idx,:]).to(device)
                                img_batch = img_data[batch_idx,:].to(device)

                                # forward + backward + optimize
                                tic = time.time()
                                optimizer.zero_grad()
                                outputs = net(img_batch).squeeze()

                                loss = criterion(outputs, neural_batch.float()) + smoothing_laplacian_loss(model_core.w_s, 
                                                                                        device=device, 
                                                                                        weight=smooth_weight) \
                                                                                + sparse_weight * torch.norm(model_core.w_f,1)
                                #Other option for reduction is 'sum'
                                #Loss calculation: MSE + Laplacian + L1 (+ L2)

                                loss.backward()
                                optimizer.step()
                                toc = time.time()

                                cum_time += toc - tic
                                cum_loss += loss.data.cpu()

                                # output & test
                                if epoch % grid_save_epochs == grid_save_epochs - 1:
                                    if device.type == "cuda":
                                        torch.cuda.empty_cache()
                                    elif device.type == "mps":
                                        torch.mps.empty_cache()

                                    neural_batch = torch.tensor(train_data[batch_idx,:]).to(device)
                                    img_batch = img_data[batch_idx,:].to(device)
                                    
                                    val_outputs = net(img_batch).squeeze()
                                    corrs = []
                                    for n in range(val_outputs.shape[1]):
                                        corrs.append(np.corrcoef(val_outputs[:,n].cpu().detach().numpy(),neural_batch[:,n].squeeze().cpu().detach().numpy())[1,0])
                                    val_corr = np.median(corrs)
                                    all_corr = np.array(corrs)
                                    
                                    # print and plot time / loss
                                    print('======')
                                    print(time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime()))
                                    no_epoch = epoch / (grid_save_epochs - 1)
                                    mean_loss = cum_loss / float(grid_save_epochs)
                                    if mean_loss.is_cuda:
                                        mean_loss = mean_loss.data.cpu()
                                    cum_time = 0.0
                                    cum_loss = 0.0

                            params.append([layer,learning_rate,smooth_weight,sparse_weight,weight_decay])
                            val_corrs.append(val_corr)
                            all_corrs.append(all_corr)
                            logger.info(f"[{manual_index}]: average corr: {val_corr} from {len(all_corr)} electrodes. all: {all_corr.shape}")

                            #print('======================')
                            # print(f'learning rate: {learning_rate}')
                            # print(f'smooth weight: {smooth_weight}')
                            # print(f'sparse weight: {sparse_weight}')
                            # print(f'weight decay: {weight_decay}')
                            # print(f'Validation corr: {val_corr:.3f}')
                            pbar.set_description(
                                # f"layer={layer}, lr={learning_rate}, "
                                # f"smooth={smooth_weight}, sparse={sparse_weight}, wd={weight_decay}"
                            )
                            pbar.update(1)
                            #print('======')
            
            if debug: #debug mode to run only one iteration
                print("debug mode: break after one backbone")
                break

            # save results per layers
            per_layer_grid_filename = grid_filename.replace(".pkl", f"_{layer}.pkl")
            logger.info(f"Saving intermediate grid search results for layer {layer} to {per_layer_grid_filename}")
            output = {'val_corrs':np.array(val_corrs), 'params':params, 'all_corrs':all_corrs}
            f = open(per_layer_grid_filename,"wb")
            pickle.dump(output,f) #save best hyperparameters as pkl files
            f.close()

        pbar.close()
        
        # extract winning params
        val_corrs = np.array(val_corrs)
        layer = params[np.where(val_corrs==val_corrs.max())[0][0].astype('int')][0] #extract best layer
        learning_rate = params[np.where(val_corrs==val_corrs.max())[0][0].astype('int')][1]
        smooth_weight = params[np.where(val_corrs==val_corrs.max())[0][0].astype('int')][2]
        sparse_weight = params[np.where(val_corrs==val_corrs.max())[0][0].astype('int')][3]
        weight_decay = params[np.where(val_corrs==val_corrs.max())[0][0].astype('int')][4]

        if fixed_layer is not None:
            best_layer = fixed_layer

        # print winning params
        print('======================')
        print('Best backbone is: ' + layer)
        print('Best learning rate is: ' + str(learning_rate))
        print('Best smooth weight is: ' + str(smooth_weight))
        print('Best sparse weight is: ' + str(sparse_weight))
        print('Best weight decay is: ' + str(weight_decay))
        
        # save params for all patterns
        output = {'val_corrs':val_corrs, 'params':params, 'all_corrs':all_corrs}
        f = open(grid_filename,"wb")
        pickle.dump(output,f) #save best hyperparameters as pkl files
        f.close()
    elif use_Optuna: #find the best parameters using Oputuna

        print("Starting Optuna search...")

        import optuna
        from sklearn.model_selection import KFold

        
        params = []
        val_corrs = []
        all_corrs = []
        
        def objective(trial): #function for Oputuna
            # 1. Sample hyperparameters
            if fixed_layer is not None: #if fixed_layer is given, do not search about layer in Oputuna searching
                layer = fixed_layer

                print("Using fixed layer: ", fixed_layer)
            else:
                layer = trial.suggest_categorical("layer", layers) #else, search about layers in Oputuna searching
            
            learning_rate = trial.suggest_float("learning_rate", 1e-6, 1e-2, log=True)
            smooth_weight = trial.suggest_float("smooth_weight", 1e-6, 2e-1, log=True)
            sparse_weight = 1e-8
            weight_decay  = trial.suggest_float("weight_decay", 1e-7, 1e-1, log=True)

            # --- reproducibility ---
            set_seed(seed)

            # --- model ---
            pretrained_model = inceptionv1(pretrained=True).to(device)
            net = Model(pretrained_model, layer, n_neurons, device)
            net.initialize()
            net = net.to(device)
            if device.type == "cuda" and torch.cuda.device_count() > 1:
                net = torch.nn.DataParallel(net).to(device)

            model_core = net.module if hasattr(net, "module") else net

            # --- loss / optimizer / scheduler ---
            criterion = torch.nn.MSELoss(reduction="mean")
            optimizer = torch.optim.Adam(
                [model_core.w_s, model_core.w_f],
                lr=learning_rate,
                weight_decay=weight_decay
            )
            scheduler = torch.optim.lr_scheduler.StepLR(
                optimizer,
                step_size=lr_decay_step,
                gamma=lr_decay_gamma
            )

            #fix validation data just in case
            batch_idx = np.random.choice(
                    np.arange(train_data.shape[0]),
                    size=batch_size,
                    replace=False
                ).astype(int)
            val_neural_batch = torch.tensor(train_data[batch_idx, :]).to(device)
            val_img_batch = img_data[batch_idx, :].to(device)

            # --- training loop (same structure as grid search) ---
            for epoch in range(grid_epochs):

                if device.type == "cuda":
                    torch.cuda.empty_cache()
                elif device.type == "mps":
                    torch.mps.empty_cache()

                batch_idx = np.random.choice(
                    np.arange(train_data.shape[0]),
                    size=batch_size,
                    replace=False
                ).astype(int)

                neural_batch = torch.tensor(train_data[batch_idx, :]).to(device)
                img_batch = img_data[batch_idx, :].to(device)

                optimizer.zero_grad()
                outputs = net(img_batch).squeeze()

                loss = (
                    criterion(outputs, neural_batch.float())
                    + smoothing_laplacian_loss(model_core.w_s, device=device, weight=smooth_weight)
                    + sparse_weight * torch.norm(model_core.w_f, 1)
                )
                loss.backward()
                optimizer.step()
                scheduler.step()

            # --- validation metric (use same "median corr" idea) ---
            with torch.no_grad():
                val_outputs = net(val_img_batch).squeeze() #assess curent model based on latest image batch data

                corrs = []
                for n in range(val_outputs.shape[1]):
                    corrs.append(
                        np.corrcoef(
                            val_outputs[:, n].cpu().detach().numpy(),
                            val_neural_batch[:, n].cpu().detach().numpy().squeeze()
                        )[1, 0]
                    )
                val_corr = float(np.median(corrs))

            # --- store trial results in the same format as grid search ---
            params.append([layer, learning_rate, smooth_weight, sparse_weight, weight_decay])
            val_corrs.append(val_corr)
            all_corrs.append(np.array(corrs))

            return val_corr
            
        def _normalize_storage(storage_path_or_uri):
            if storage_path_or_uri is None:
                return None
            if "://" in storage_path_or_uri:
                return storage_path_or_uri
            return f"sqlite:///{os.path.abspath(storage_path_or_uri)}"

        def _pick_study_name(storage_uri, fixed_layer_name, fallback_name):
            # Only auto-pick from DB when searching a single fixed layer.
            if storage_uri is None or fixed_layer_name is None or fixed_layer_name == "ALL":
                return fallback_name
            try:
                summaries = optuna.get_all_study_summaries(storage=storage_uri)
            except Exception as e:
                logger.warning(f"Could not read studies from storage: {e}. Fallback to {fallback_name}")
                return fallback_name

            names = [s.study_name for s in summaries]
            layer_hits = [n for n in names if fixed_layer_name in n]
            if not layer_hits:
                logger.info(f"No prior study found for layer={fixed_layer_name}. Using new study {fallback_name}")
                return fallback_name

            exact_hits = [n for n in layer_hits if n.endswith(f"_{fixed_layer_name}") or n == fixed_layer_name]
            selected = exact_hits[0] if exact_hits else layer_hits[0]
            logger.info(f"Resuming study '{selected}' for fixed_layer={fixed_layer_name}")
            return selected

        storage_uri = _normalize_storage(optuna_storage)
        fallback_study_name = os.path.splitext(os.path.basename(grid_filename))[0]
        study_name = _pick_study_name(storage_uri, fixed_layer, fallback_study_name)

        if storage_uri is None:
            study = optuna.create_study(direction="maximize")
            logger.info("Optuna running in-memory (no persistent history).")
        else:
            study = optuna.create_study(
                direction="maximize",
                study_name=study_name,
                storage=storage_uri,
                load_if_exists=True,
            )
            logger.info(f"Optuna storage={storage_uri}, study={study_name}, existing_trials={len(study.trials)}")
        study.optimize(objective, n_trials=150)

        print("Best parameters:", study.best_params)
        print("Best validation corr:", study.best_value)

        best = study.best_trial
        if fixed_layer is not None:
            best_layer = fixed_layer
        else:
            best_layer = best.params["layer"]

        learning_rate = best.params["learning_rate"]
        smooth_weight = best.params["smooth_weight"]
        # sparse_weight = best.params["sparse_weight"]
        sparse_weight = 1e-8
        weight_decay = best.params["weight_decay"]

        # Convert to numpy arrays (to match your grid_search branch behavior)
        val_corrs = np.array(val_corrs)
        all_corrs = np.array(all_corrs)

        # save results per layers (same style as grid search)
        unique_layers = np.unique(np.asarray(params)[:, 0]) if len(params) > 0 else []
        for layer_name in unique_layers:
            layer_indices = [i for i, p in enumerate(params) if p[0] == layer_name]
            output_layer = {
                'val_corrs': val_corrs[layer_indices],
                'params': [params[i] for i in layer_indices],
                'all_corrs': all_corrs[layer_indices],
            }
            per_layer_grid_filename = grid_filename.replace(".pkl", f"_{layer_name}.pkl")
            logger.info(f"Saving intermediate Optuna results for layer {layer_name} to {per_layer_grid_filename}")
            with open(per_layer_grid_filename, "wb") as f:
                pickle.dump(output_layer, f)

        # save params
        output = {'val_corrs':val_corrs, 'params':params, 'all_corrs':all_corrs}
        f = open(grid_filename,"wb")
        print("Saving Optuna search results to ", grid_filename)
        pickle.dump(output,f) #save best hyperparameters as pkl files
        f.close()
        
    else: #load parameters best parameters from given parameter files

        #load whole parameter
        print('===========Parameters are loaded===========')
        f = open(grid_filename,"rb") #load pre-found grid
        cc = pickle.load(f)
        val_corrs = cc['val_corrs']
        params = cc['params']
        all_corrs = np.asarray(cc['all_corrs']) #should be [num of electrodes, num of patterns], based on one ROI

        # Filter all_corrs by fixed_layer if applicable
        if fixed_layer is not None and fixed_layer != "ALL":
            logger.info(f"Filtering loaded correlations for fixed layer: {fixed_layer}. shape before: {all_corrs.shape}, {val_corrs.shape}, {len(params)}")
            #conv2d1. shape before: (528, 320)-(num of patterns, num of electrodes), (528,), 528 = (num of patterns, currently 2 param patterns and 11 layers, num of good electrodes)
            
            all_layers = np.asarray(params)[:, 0]
            fixed_layer_indices = np.where(all_layers == fixed_layer)[0] #here do not care electrode
            all_corrs = all_corrs[fixed_layer_indices] #-> this process extract only paraters using specified layer
            val_corrs = val_corrs[fixed_layer_indices]
            params = [params[i] for i in fixed_layer_indices]

            logger.info(f"after slicing: {all_corrs.shape}, {val_corrs.shape}, {len(params)}")
            #(48, 320), (48,), 48, here, still preserve all electrodes

        if train_array_id is not None:
            logger.info(f"Selecting best parameters for array {train_array_id} from loaded grid search results - {val_corrs.shape, all_corrs.shape}") #(2,), (2, 157)

            #1 extract corrs for the given array. note that train_array_id is local ID within given ROI
            if all_corrs.shape[1] == 64:
                per_array_corrs = all_corrs[:, 64*train_array_id:64*(train_array_id+1)] #-> #(48, 64)
            else:
                per_array_corrs = all_corrs
            
            logger.info(f"per_array_corrs: {per_array_corrs.shape}")
            
            #2. if channel mask is given, consider only good electrodes to decide the best parameters
            if channel_mask is not None:
                per_array_corrs = per_array_corrs[:, channel_mask]

            #3. take an average across good electrodes
            logger.info(f"per_array_corrs: {per_array_corrs.shape}")
            val_corrs = np.average(per_array_corrs, axis=1) #-> #(48, 1)
            logger.info(f"per_array_corrs shape after channel mask: {per_array_corrs.shape, val_corrs.shape}") #((48, 44), (48,))
            best_param_idx = np.nanargmax(val_corrs)  # index of best validation corr for the given array
            best_params = params[best_param_idx]

            logger.info(f"Best parameters for array {train_array_id}: {best_params}")
        else: #load parameters based on all arrays (same as original code)
            logger.info("Selecting best parameters based on all arrays.")
            best_idx = int(np.nanargmax(val_corrs))  # index of best validation corr (ignores NaNs)
            best_corr = float(val_corrs[best_idx])
            best_params = params[best_idx]

            logger.info(f"Best validation corr across all arrays: {best_corr}")

        # original code
        # all_layers =  np.asarray(params)[:,0] #all layers saved in pkl
        # val_corrs = np.array(val_corrs)
        # max_layer = (np.max(val_corrs[all_layers == layer])) #given layers by args will be used here
        # good_params = params[np.where(val_corrs==max_layer)[0][0].astype('int')] #select the best layer in the given layers

        # saved as [layer, learning_rate, smooth_weight, sparse_weight, weight_decay]
        best_layer = best_params[0]
        learning_rate = best_params[1]
        smooth_weight = best_params[2]
        sparse_weight = best_params[3]
        weight_decay = best_params[4]

    return (
        learning_rate,
        smooth_weight,
        sparse_weight,
        weight_decay,
        best_layer,
        val_corrs,
        params
    )
