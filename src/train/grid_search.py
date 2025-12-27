######
# Grid search:
######

import pickle
import numpy as np
import torch
from lucent.util import set_seed

from tqdm import tqdm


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
        layer, # (only used when grid_search=False)
        grid_filename, #if load pre-trained parameters
        use_grid_search=False,
        use_Oputuna=False,
        debug=False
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
                            pretrained_model = inceptionv1(pretrained=True)
                            net = Model(pretrained_model,layer,n_neurons,device)
                            net.initialize()
                            net = torch.nn.DataParallel(net)
                            net = net.to(device)

                            # loss function
                            criterion = torch.nn.MSELoss()

                            # optimizer and lr scheduler
                            optimizer = torch.optim.Adam(
                                [net.module.w_s,net.module.w_f],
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

                                loss = criterion(outputs, neural_batch.float()) + smoothing_laplacian_loss(net.module.w_s, 
                                                                                        device=device, 
                                                                                        weight=smooth_weight) \
                                                                                + sparse_weight * torch.norm(net.module.w_f,1)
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
    elif use_Oputuna: #find the best parameters using Oputuna

        import optuna
        print("Starting Optuna search...")
        
        params = []
        val_corrs = []
        
        def objective(trial): #function for Oputuna
            # 1. Sample hyperparameters
            layer = trial.suggest_categorical("layer", layers)
            learning_rate = trial.suggest_loguniform("learning_rate", 1e-5, 1e-2)
            smooth_weight = trial.suggest_loguniform("smooth_weight", 1e-6, 1e-2)
            sparse_weight = trial.suggest_loguniform("sparse_weight", 1e-6, 1e-2)
            weight_decay = trial.suggest_loguniform("weight_decay", 1e-6, 1e-3)

            # --- reproducibility ---
            set_seed(seed)

            # --- model ---
            pretrained_model = inceptionv1(pretrained=True)
            net = Model(pretrained_model, layer, n_neurons, device)
            net.initialize()
            net = torch.nn.DataParallel(net).to(device)

            # --- loss / optimizer / scheduler ---
            criterion = torch.nn.MSELoss()
            optimizer = torch.optim.Adam(
                [net.module.w_s, net.module.w_f],
                lr=learning_rate,
                weight_decay=weight_decay
            )
            scheduler = torch.optim.lr_scheduler.StepLR(
                optimizer,
                step_size=lr_decay_step,
                gamma=lr_decay_gamma
            )

            # --- training loop (same structure as grid search) ---
            optimizer.step()
            for epoch in range(grid_epochs):
                scheduler.step()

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
                    + smoothing_laplacian_loss(net.module.w_s, device=device, weight=smooth_weight)
                    + sparse_weight * torch.norm(net.module.w_f, 1)
                )
                loss.backward()
                optimizer.step()

            # --- validation metric (use same "median corr" idea) ---
            with torch.no_grad():
                # you currently validate on the same sampled batch in grid search.
                # Keep consistent here (you can swap to a true held-out set if you have one).
                val_outputs = net(img_batch).squeeze()

                corrs = []
                for n in range(val_outputs.shape[1]):
                    corrs.append(
                        np.corrcoef(
                            val_outputs[:, n].cpu().detach().numpy(),
                            neural_batch[:, n].cpu().detach().numpy().squeeze()
                        )[1, 0]
                    )
                val_corr = float(np.median(corrs))

            # --- store trial results in the same format as grid search ---
            params.append([layer, learning_rate, smooth_weight, sparse_weight, weight_decay])
            val_corrs.append(val_corr)

            return val_corr
        
        study = optuna.create_study(direction="maximize")
        study.optimize(objective, n_trials=50)

        print("Best parameters:", study.best_params)
        print("Best validation corr:", study.best_value)

        best = study.best_trial
        layer = best.params["layer"]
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
        # print('Backbone:', layer)
        f = open(grid_filename,"rb") #load pre-found grid
        cc = pickle.load(f)
        val_corrs = cc['val_corrs']
        params = cc['params']
        all_layers =  np.asarray(params)[:,0]
        # print('Available layers in grid search:', all_layers)
        val_corrs = np.array(val_corrs)
        max_layer = (np.max(val_corrs[all_layers == layer])) #given layers by args will be used here
        good_params = params[np.where(val_corrs==max_layer)[0][0].astype('int')] #select the best layer in the given layers
        learning_rate = good_params[1]
        smooth_weight = good_params[2]
        sparse_weight = good_params[3]
        weight_decay = good_params[4]

    return (
        learning_rate,
        smooth_weight,
        sparse_weight,
        weight_decay,
        layer,
        val_corrs,
        params
    )