######
# Grid search:
######

import pickle
import numpy as np
import torch
from lucent.util import set_seed

from tqdm import tqdm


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
    ):
    iter1_done = False
    if use_grid_search:

        print('Starting grid search...')
        params = []
        val_corrs = []

        total_combos = (
            len(layers)
            * len(learning_rates)
            * len(smooth_weights)
            * len(sparse_weights)
            * len(weight_decays)
            * grid_epochs
        )
        print(f"Total grid search combinations: {total_combos}")
        pbar = tqdm(total=total_combos)

        for layer in layers:
            print('======================')
            print('Backbone: ' + layer)
            for learning_rate in learning_rates:
                for smooth_weight in smooth_weights:
                    for sparse_weight in sparse_weights:
                        for weight_decay in weight_decays:

                            print(f"Current settings: layer={layer}, lr={learning_rate}, smooth={smooth_weight}, sparse={sparse_weight}, wd={weight_decay}")
                            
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
                            net = net.to(device)
                            if device.type == "cuda" and torch.cuda.device_count() > 1:
                                net = torch.nn.DataParallel(net)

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
                            #print('======================')
                            # print(f'learning rate: {learning_rate}')
                            # print(f'smooth weight: {smooth_weight}')
                            # print(f'sparse weight: {sparse_weight}')
                            # print(f'weight decay: {weight_decay}')
                            # print(f'Validation corr: {val_corr:.3f}')
                            pbar.set_description(
                                f"layer={layer}, lr={learning_rate}, "
                                f"smooth={smooth_weight}, sparse={sparse_weight}, wd={weight_decay}"
                            )
                            pbar.update(1)
                            #print('======')
            
            if debug: #debug mode to run only one iteration
                print("debug mode: break after one backbone")
                break

        pbar.close()

        #task: save all val_corrs and params for each layers
        
        # extract winning params
        val_corrs = np.array(val_corrs)
        layer = params[np.where(val_corrs==val_corrs.max())[0][0].astype('int')][0] #extract best layer
        learning_rate = params[np.where(val_corrs==val_corrs.max())[0][0].astype('int')][1]
        smooth_weight = params[np.where(val_corrs==val_corrs.max())[0][0].astype('int')][2]
        sparse_weight = params[np.where(val_corrs==val_corrs.max())[0][0].astype('int')][3]
        weight_decay = params[np.where(val_corrs==val_corrs.max())[0][0].astype('int')][4]

        # print winning params
        print('======================')
        print('Best backbone is: ' + layer)
        print('Best learning rate is: ' + str(learning_rate))
        print('Best smooth weight is: ' + str(smooth_weight))
        print('Best sparse weight is: ' + str(sparse_weight))
        print('Best weight decay is: ' + str(weight_decay))
        
        # save params
        output = {'val_corrs':val_corrs, 'params':params}
        f = open(grid_filename,"wb")
        pickle.dump(output,f) #save best hyperparameters as pkl files
        f.close()
    elif use_Optuna: #find the best parameters using Oputuna

        print("Starting Optuna search...")

        import optuna
        from sklearn.model_selection import KFold
        
        params = []
        val_corrs = []

        # ---- make folds once (fixed) for reproducibility ----
        if use_CV:
            k=5
            kf = KFold(n_splits=k, shuffle=True, random_state=seed)
            folds = list(kf.split(np.arange(train_data.shape[0])))
        
        def objective(trial): #function for Oputuna
            # 1. Sample hyperparameters
            if fixed_layer is not None: #if fixed_layer is given, do not search about layer in Oputuna searching
                layer = fixed_layer

                print("Using fixed layer: ", fixed_layer)
            else:
                layer = trial.suggest_categorical("layer", layers) #else, search about layers in Oputuna searching
            
            learning_rate = trial.suggest_float("learning_rate", 1e-5, 1e-2, log=True)
            smooth_weight = trial.suggest_float("smooth_weight", 1e-6, 1e-2, log=True)
            sparse_weight = trial.suggest_float("sparse_weight", 1e-6, 1e-2, log=True)
            weight_decay  = trial.suggest_float("weight_decay", 1e-6, 1e-3, log=True)

            fold_scores = []

            # 2) K-fold CV
            if use_CV:
                for fold_id, (tr_idx, va_idx) in enumerate(folds):
                    set_seed(seed + fold_id) # reproducibility (same init per fold)
                    print(f"--- Fold {fold_id+1}/{k} ---")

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

                    # --- fold data indices ---
                    tr_idx = tr_idx.astype(int)
                    va_idx = va_idx.astype(int)

                    # --- training loop ---
                    for epoch in range(grid_epochs):
                        if device.type == "cuda":
                            torch.cuda.empty_cache()
                        elif device.type == "mps":
                            torch.mps.empty_cache()

                        # sample a minibatch ONLY from fold-train set
                        bsz = min(batch_size, tr_idx.shape[0])
                        batch_ids = np.random.choice(tr_idx, size=bsz, replace=False).astype(int)

                        neural_batch = torch.tensor(train_data[batch_ids, :], device=device)
                        img_batch = img_data[batch_ids, :].to(device)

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

                    # --- validation metric on fold-val set ---
                    with torch.no_grad():
                        neural_val = torch.tensor(train_data[va_idx, :], device=device)
                        img_val = img_data[va_idx, :].to(device)

                        # val_outputs = net(img_val).squeeze() -> crush!!!
                        eval_batch_size=16
                        val_outputs = predict_in_chunks(net, img_val, chunk_size=eval_batch_size)

                        fold_val_corr = median_corr(val_outputs, neural_val)
                        fold_scores.append(fold_val_corr)

                # 3) summarize results from ran folds
                val_corr = float(np.mean(fold_scores)) #calculate mean of folds' scores

                # store trial results
                params.append([layer, learning_rate, smooth_weight, sparse_weight, weight_decay])
                val_corrs.append(val_corr)

                return val_corr
            else: #normal Oputuna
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

                return val_corr
            
        study = optuna.create_study(direction="maximize")
        study.optimize(objective, n_trials=300)

        print("Best parameters:", study.best_params)
        print("Best validation corr:", study.best_value)

        best = study.best_trial
        if fixed_layer is not None:
            best_layer = fixed_layer
        else:
            best_layer = best.params["layer"]

        learning_rate = best.params["learning_rate"]
        smooth_weight = best.params["smooth_weight"]
        sparse_weight = best.params["sparse_weight"]
        weight_decay = best.params["weight_decay"]

        # Convert to numpy arrays (to match your grid_search branch behavior)
        val_corrs = np.array(val_corrs)

        # save params
        output = {'val_corrs':val_corrs, 'params':params}
        f = open(grid_filename,"wb")
        pickle.dump(output,f) #save best hyperparameters as pkl files
        f.close()
        
    else:   
        print('===========Parameters are loaded===========')
        f = open(grid_filename,"rb") #load pre-found grid
        cc = pickle.load(f)
        val_corrs = cc['val_corrs']
        params = cc['params']

        # original code
        # all_layers =  np.asarray(params)[:,0] #all layers saved in pkl
        # val_corrs = np.array(val_corrs)
        # max_layer = (np.max(val_corrs[all_layers == layer])) #given layers by args will be used here
        # good_params = params[np.where(val_corrs==max_layer)[0][0].astype('int')] #select the best layer in the given layers
        
        # get the index of max val_corrs and retrieve corresponding params
        best_idx = int(np.nanargmax(val_corrs))  # index of best validation corr (ignores NaNs)
        best_corr = float(val_corrs[best_idx])
        best_params = params[best_idx]

        # saved as [layer, learning_rate, smooth_weight, sparse_weight, weight_decay]
        best_layer = best_params[0]
        learning_rate = best_params[1]
        smooth_weight = best_params[2]
        sparse_weight = best_params[3]
        weight_decay = best_params[4]

        print("best_corr:", best_corr)
        print("best_layer:", best_layer)
        print("best_params:", best_params)

    return (
        learning_rate,
        smooth_weight,
        sparse_weight,
        weight_decay,
        best_layer,
        val_corrs,
        params
    )