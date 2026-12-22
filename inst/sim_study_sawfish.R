# Adapting simulation study 2: population trend from Conn's 2025 Environmetrics
# paper for use with sawfish.  This version IGNORES SPACE since inference focuses
# on PHSPs to get around any weirdness with female sampling.
# First year survival is also fixed to values from Carlson in this version.
# UPDATED: GPU Pre-Sorting, Dynamic Batch Sizing, 1D GLM Reduction, Overflow Masking, Eq. Breed Proportions, NA Re-rolls, & Hardware Optimizations
#         Removed Nbreed_outlier (restriction on max Nbreed), changed to cubic spline in F-P and median-standardized Euclidean Distance in posterior selection
#         [MODIFIED]: Multi-scenario design (N_init x FNR + misspecified survival), dynamic per-batch PyTorch max_pop & batch_size, TMB maximum pseudo-likelihood, Bias/Coverage/CV tracking

library(fishSim)
library(spatstat)
library(parallel)
library(tidyverse)
library(ids)
py312_path <- "C:/Users/paul.conn/AppData/Local/Programs/Python/Python312/python.exe"
if (file.exists(py312_path)) {
  Sys.setenv(RETICULATE_PYTHON = py312_path)
}
library(reticulate)
if (file.exists(py312_path) && !reticulate::py_available(initialize = FALSE)) {
  reticulate::use_python(py312_path, required = TRUE)
}
library(splines)
library(TMB)

st_time = Sys.time()

initial.seed = 1111
set.seed(initial.seed)

n_sim = 500
n_ABC_sims = 30000
abc_quantile = 0.02

# Hardware optimization parameters
gpu_memory_budget = 15000000 
gpu_batch_size_cap = 500

first_breed = 8 
prop_annual = 0.1  
max_age = 30
n_ages = max_age+1

pups_per_fem_lo = 7
pups_per_fem_hi = 14
pups_per_fem = mean(c(pups_per_fem_lo,pups_per_fem_hi))

N_init = 600

Surv_M = Surv_Z = c(0.87,0.87,0.89,0.90,0.91,0.92,0.92,rep(0.93,5),rep(0.94,18),0)
surv_mult = 0.686 
surv_mult_pups = 1.0  
Surv_Z[7:30]=Surv_Z[7:30]*surv_mult
Surv_Z[1]=Surv_Z[1]*surv_mult_pups
ageMort = 1-Surv_Z

n_ages_mature = max_age - first_breed + 1
Breed_prop = matrix(0, max_age - first_breed + 1, 2)
Breed_trans_mat = matrix(c(0.1, 0.9, 1.0, 0), 2, 2)
Eig_vectors = eigen(Breed_trans_mat)$vectors
Breed_prop[1,1] = (Eig_vectors[,1] / sum(Eig_vectors[,1]))[1]  
Breed_prop[1,2] = 1 - Breed_prop[1,1]
for(iage in 2:n_ages_mature) {
  Breed_prop[iage,] = c(Breed_prop[iage-1,2] + Breed_prop[iage-1,1]*prop_annual, Breed_prop[iage-1,1]*0.9)
}

eq_breed_prob = Breed_prop[1,1]

L = matrix(0,max_age+1,max_age+1)
L[1,(first_breed+1):max_age]=Surv_Z[(first_breed+1):max_age] * eq_breed_prob * 10.5 * 0.5   
L[2,1]=Surv_Z[1]
for(i in 1:29){
  L[i+2,i+1]=Surv_Z[i+1]
}
Age_props = Re(eigen(L)$vectors[,1]/sum(eigen(L)$vectors[,1]))  

calc_lambda_all_ages <- function(mult) {
  S_tmp <- Surv_M
  S_tmp[1:30] <- S_tmp[1:30] * mult
  L_tmp <- matrix(0, max_age + 1, max_age + 1)
  L_tmp[1, (first_breed + 1):max_age] <- S_tmp[(first_breed + 1):max_age] * eq_breed_prob * 10.5 * 0.5
  L_tmp[2, 1] <- S_tmp[1]
  for (i in 1:29) {
    L_tmp[i + 2, i + 1] <- S_tmp[i + 1]
  }
  max(Re(eigen(L_tmp)$values)) - 1.0
}
surv_mult_all <- uniroot(calc_lambda_all_ages, interval = c(0.4, 1.0), tol = 1e-10)$root
cat(sprintf("Calculated all-ages survival multiplier for lambda = 1.0: %.6f\n", surv_mult_all))

Surv_Z_misspec <- Surv_M
Surv_Z_misspec[1:30] <- Surv_Z_misspec[1:30] * surv_mult_all
ageMort_misspec <- 1 - Surv_Z_misspec
L_misspec <- matrix(0, max_age + 1, max_age + 1)
L_misspec[1, (first_breed + 1):max_age] <- Surv_Z_misspec[(first_breed + 1):max_age] * eq_breed_prob * 10.5 * 0.5
L_misspec[2, 1] <- Surv_Z_misspec[1]
for (i in 1:29) {
  L_misspec[i + 2, i + 1] <- Surv_Z_misspec[i + 1]
}

# [MODIFIED]: Scaled down to 3 scenarios (N_init = 2000 & 4000, fixed FNR = 0.44, misspec sensitivity at N_init = 2000)
scenarios_df <- data.frame(
  sc_name    = c("N2000_FNR0.44_base",
                 "N4000_FNR0.44_base",
                 "N2000_FNR0.44_misspec"),
  N_init     = c(2000, 4000, 2000),
  fnr        = c(0.44, 0.44, 0.44),
  misspec    = c(FALSE, FALSE, TRUE),
  stringsAsFactors = FALSE
)
scenarios_df$n_init_lo <- scenarios_df$N_init / 4
scenarios_df$n_init_hi <- scenarios_df$N_init * 4

fname="ppec_subset_strata.csv"
if(!file.exists(fname)) {
  warning(paste("File", fname, "not found in working directory! Using randomly generated dummy sawfish_samples data instead."), immediate. = TRUE)
  sawfish_samples <- data.frame(year=sample(2010:2020, 100, replace=T), sex=sample(c("M","F"), 100, replace=T), age_yrs=sample(0:3, 100, replace=T))
} else {
  sawfish_samples <- read.csv(fname)
  sawfish_samples <- sawfish_samples[-which(sawfish_samples$sex=="U"),]  
  sawfish_samples$age_yrs = floor(sawfish_samples$age_yrs) 
}
Samples_per_year_ysa = table(sawfish_samples$year,sawfish_samples$sex,sawfish_samples$age_yrs)

n_yrs = 60
N_yrs_sample = c(50:60)
n_yrs_sample = length(N_yrs_sample)
max_age_sample = 3
N_tas = array (0,dim=c(n_yrs,n_ages-1,2)) 
N_tas2 = array (0,dim=c(n_yrs,n_ages,2)) 
Nb_ts = array(0,dim=c(n_yrs,2))  
Yrs = c(1:n_yrs)
hsp_false_neg = .4405  

samp_targets_array <- unname(as.array(Samples_per_year_ysa))
Mito_props = c(0.461,0.230,0.075,0.044,0.037,0.025,0.019,0.019,0.01,0.01,0.008,rep(.062/12,12)) 

Const = list("n_yrs"=n_yrs,"n_ages"=n_ages,"Samples_per_year"=Samples_per_year_ysa,
             "N_yrs_sample"=N_yrs_sample, "Nb_ts"=Nb_ts,
             "N_tas"=N_tas,"N_tas2"=N_tas2,
             "first_breed"=first_breed+1,  
             "pups_per_fem_lo" = pups_per_fem_lo,"pups_per_fem_hi" = pups_per_fem_hi,
             "Mito_props"=Mito_props, "hsp_false_neg"=hsp_false_neg, "DEBUG"=TRUE)

inputs_true <- list(N_inits=N_init, curMort=ageMort, prop_annual = prop_annual, Breed_prop=Breed_prop[,1], multiple_pat = TRUE, L=L, Const=Const)

All_results <- vector("list", nrow(scenarios_df))
names(All_results) <- scenarios_df$sc_name

# ------------------------------------------------------------------------------
# 2. EMBEDDED PYTHON GPU SIMULATOR
# ------------------------------------------------------------------------------
cat("Initializing Python GPU environment...\n")
py_code <- "
import math
import torch
import numpy as np
import pandas as pd

def generate_abc_reference_table(n_sims, surv_m, breed_prop_init, mito_props, samp_targets, device_name='cuda', batch_size=500, memory_budget=15000000, n_init_lo=200, n_init_hi=1000, hsp_false_neg=0.4405):
    device = torch.device(device_name if torch.cuda.is_available() else 'cpu')

    n_yrs = 60
    n_ages = 31
    first_breed = 9
    eq_breed_prob = float(breed_prop_init[0])

    surv_m_cpu = torch.tensor(surv_m, dtype=torch.float32, device='cpu')
    surv_m_t   = surv_m_cpu.to(device)
    breed_prop_t = torch.tensor(breed_prop_init, dtype=torch.float32, device=device)
    mito_props_t = torch.tensor(mito_props, dtype=torch.float32, device=device)

    # Pre-extract non-zero sampling strata on CPU (eliminates per-stratum CUDA syncs)
    samp_targets_np = np.asarray(samp_targets, dtype=np.int64)
    yr_strata = {}
    total_samp_cap = 0
    for yr_idx in range(min(11, samp_targets_np.shape[0])):
        strata_list = []
        for is_idx in range(2):
            target_sex = (is_idx == 0)
            for ia_idx in range(samp_targets_np.shape[2]):
                tn = int(samp_targets_np[yr_idx, is_idx, ia_idx])
                if tn > 0:
                    strata_list.append((target_sex, ia_idx + 1, tn, total_samp_cap))
                    total_samp_cap += tn
        yr_strata[50 + yr_idx] = strata_list

    n_sims_total = int(n_sims)
    N_inits_all = (
        torch.empty(n_sims_total, device='cpu')
        .uniform_(math.log(float(n_init_lo)), math.log(float(n_init_hi)))
        .exp_()
        .round()
        .long()
        .clamp(min=int(n_init_lo), max=int(n_init_hi))
    )
    survA_all = torch.empty(n_sims_total, device='cpu').uniform_(0.5, 1.0)
    leslie_idx = torch.arange(30, device='cpu')

    S_all = surv_m_cpu.unsqueeze(0).repeat(n_sims_total, 1)
    S_all[:, 6:30] *= survA_all.unsqueeze(1)
    L_all = torch.zeros((n_sims_total, n_ages, n_ages), dtype=torch.float32, device='cpu')
    L_all[:, 0, 8:30] = S_all[:, 8:30] * eq_breed_prob * 10.5 * 0.5
    L_all[:, leslie_idx + 1, leslie_idx] = S_all[:, leslie_idx]
    vals, vecs = torch.linalg.eig(L_all)
    lambdas = vals.real.max(dim=1).values

    valid_mask = (lambdas >= 0.95) & (lambdas <= 1.05)
    while not valid_mask.all():
        inv_idx = (~valid_mask).nonzero(as_tuple=True)[0]
        num_inv = len(inv_idx)
        survA_new = torch.empty(num_inv, device='cpu').uniform_(0.5, 1.0)
        survA_all[inv_idx] = survA_new

        S_inv = surv_m_cpu.unsqueeze(0).repeat(num_inv, 1)
        S_inv[:, 6:30] *= survA_new.unsqueeze(1)
        L_inv = torch.zeros((num_inv, n_ages, n_ages), dtype=torch.float32, device='cpu')
        L_inv[:, 0, 8:30] = S_inv[:, 8:30] * eq_breed_prob * 10.5 * 0.5
        L_inv[:, leslie_idx + 1, leslie_idx] = S_inv[:, leslie_idx]

        vals_inv, vecs_inv = torch.linalg.eig(L_inv)
        lambdas[inv_idx] = vals_inv.real.max(dim=1).values
        vecs[inv_idx] = vecs_inv
        vals[inv_idx] = vals_inv
        valid_mask = (lambdas >= 0.95) & (lambdas <= 1.05)

    # Reuse eigenvectors from Phase 1 (eliminates redundant per-batch eigendecomposition)
    max_eig_idx = vals.real.argmax(dim=1)
    dom_vecs = vecs[torch.arange(n_sims_total), :, max_eig_idx].real.abs()
    age_props_all = dom_vecs / dom_vecs.sum(dim=1, keepdim=True)

    near_one = torch.abs(lambdas - 1.0) < 1e-4
    geom_sum = torch.where(
        near_one,
        torch.full_like(lambdas, float(n_yrs)),
        (torch.pow(lambdas, n_yrs) - 1.0) / torch.where(near_one, torch.ones_like(lambdas), lambdas - 1.0)
    )
    est_cum_pop = torch.ceil(N_inits_all.float() * (1.0 + 0.20 * geom_sum) * 1.35).long().clamp(min=2000)

    # Decoupled living-fish buffer with periodic compaction every 10 years
    peak_mult = torch.clamp(torch.pow(lambdas, n_yrs), min=1.0)
    est_buf_slots = torch.ceil(N_inits_all.float() * peak_mult * 3.6 + 800.0).long().clamp(min=1500)

    sorted_idx = torch.argsort(est_buf_slots)
    est_buf_slots = est_buf_slots[sorted_idx]
    est_cum_pop   = est_cum_pop[sorted_idx]
    survA_all     = survA_all[sorted_idx]
    N_inits_all   = N_inits_all[sorted_idx]
    age_props_all = age_props_all[sorted_idx]

    alive_budget = max(int(memory_budget * 0.55), 2000000)
    ped_budget   = max(int(memory_budget * 2.50), 10000000)

    sims_completed = 0
    out_traj     = np.empty((n_sims_total, n_yrs), dtype=np.int32)
    out_comp     = np.empty((n_sims_total, 8), dtype=np.int32)
    out_match    = np.empty((n_sims_total, 8), dtype=np.int32)
    out_early_m  = np.empty(n_sims_total, dtype=np.int32)
    out_early_c  = np.empty(n_sims_total, dtype=np.int32)
    out_late_m   = np.empty(n_sims_total, dtype=np.int32)
    out_late_c   = np.empty(n_sims_total, dtype=np.int32)
    out_overflow = np.empty(n_sims_total, dtype=bool)

    while sims_completed < n_sims_total:
        B_max = min(int(batch_size), n_sims_total - sims_completed)
        cand_slots = est_buf_slots[sims_completed : sims_completed + B_max]
        cand_ped   = est_cum_pop[sims_completed : sims_completed + B_max].cummax(dim=0).values
        cand_Bs    = torch.arange(1, B_max + 1, device='cpu')
        valid_Bs   = (cand_Bs * cand_slots <= alive_budget) & (cand_Bs * cand_ped <= ped_budget)
        B = int(cand_Bs[valid_Bs][-1].item()) if valid_Bs.any() else 1

        max_slots = int(est_buf_slots[sims_completed + B - 1].item())
        max_ped   = int(est_cum_pop[sims_completed : sims_completed + B].max().item())

        batch_n_init = N_inits_all[sims_completed : sims_completed + B].to(device)
        batch_survA  = survA_all[sims_completed : sims_completed + B].to(device)
        age_props    = age_props_all[sims_completed : sims_completed + B].to(device)

        S_matrix = surv_m_t.unsqueeze(0).repeat(B, 1)
        S_matrix[:, 6:30] *= batch_survA.unsqueeze(1)

        seq = torch.arange(max_slots, device=device, dtype=torch.long).unsqueeze(0).expand(B, -1)
        alive = seq < batch_n_init.unsqueeze(1)
        ages = torch.zeros((B, max_slots), dtype=torch.int8, device=device)
        init_cap = int(batch_n_init.max().item())
        ages[:, :init_cap] = torch.where(
            alive[:, :init_cap],
            torch.multinomial(age_props, init_cap, replacement=True).to(torch.int8) + 1,
            ages[:, :init_cap]
        )

        birth_years = torch.full((B, max_slots), -1, dtype=torch.int8, device=device)
        birth_years[:, :init_cap] = torch.where(alive[:, :init_cap], (1 - ages[:, :init_cap]).to(torch.int8), -1)

        sexes = torch.zeros((B, max_slots), dtype=torch.bool, device=device)
        sexes[:, :init_cap] = alive[:, :init_cap] & (torch.rand((B, init_cap), device=device) > 0.5)

        mtdna = torch.zeros((B, max_slots), dtype=torch.int8, device=device)
        mtdna[:, :init_cap] = torch.where(
            alive[:, :init_cap],
            torch.multinomial(mito_props_t, init_cap, replacement=True).to(torch.int8),
            mtdna[:, :init_cap]
        )

        sampled_flag = torch.zeros((B, max_slots), dtype=torch.bool, device=device)
        perm_id = torch.full((B, max_slots), -1, dtype=torch.int32, device=device)
        perm_id[:, :init_cap] = torch.where(alive[:, :init_cap], seq[:, :init_cap].to(torch.int32), -1)

        breed_last = torch.zeros((B, max_slots), dtype=torch.bool, device=device)
        mf_init = alive[:, :init_cap] & sexes[:, :init_cap] & (ages[:, :init_cap] >= first_breed)
        m_ages = (ages[:, :init_cap] - first_breed).clamp(min=0, max=len(breed_prop_t) - 1).long()
        breed_last[:, :init_cap] = mf_init & (torch.rand((B, init_cap), device=device) < breed_prop_t[m_ages])

        ped_father   = torch.full((B, max_ped), -1, dtype=torch.int32, device=device)
        ped_mother   = torch.full((B, max_ped), -1, dtype=torch.int32, device=device)
        next_slot    = batch_n_init.clone()
        next_perm_id = batch_n_init.clone()
        curr_hi      = init_cap

        samp_perm = torch.full((B, total_samp_cap), -1, dtype=torch.int32, device=device)
        samp_byr  = torch.zeros((B, total_samp_cap), dtype=torch.int8, device=device)
        samp_mito = torch.zeros((B, total_samp_cap), dtype=torch.int8, device=device)

        b_idx_full    = torch.arange(B, device=device, dtype=torch.long).unsqueeze(1).expand(-1, max_slots)
        traj_breeders = torch.zeros((B, n_yrs), dtype=torch.int32, device=device)
        sim_overflow  = torch.zeros(B, dtype=torch.bool, device=device)
        neg_one_f     = torch.tensor(-1.0, device=device)

        for yr in range(1, n_yrs + 1):
            # Compact living individuals every 10 years to keep active slice [:curr_hi] small
            if yr in (11, 21, 31, 41, 51):
                al_sub = alive[:, :curr_hi]
                n_al = al_sub.sum(dim=1)
                new_hi = max(int(n_al.max().item()), 1)
                _, pack_idx = torch.sort((~al_sub).to(torch.int8), dim=1, stable=True)
                pack_idx = pack_idx[:, :new_hi]
                new_alive = torch.arange(new_hi, device=device).unsqueeze(0) < n_al.unsqueeze(1)

                ages_c  = ages[:, :curr_hi].gather(1, pack_idx)
                byr_c   = birth_years[:, :curr_hi].gather(1, pack_idx)
                sex_c   = sexes[:, :curr_hi].gather(1, pack_idx)
                mito_c  = mtdna[:, :curr_hi].gather(1, pack_idx)
                samp_c  = sampled_flag[:, :curr_hi].gather(1, pack_idx)
                perm_c  = perm_id[:, :curr_hi].gather(1, pack_idx)
                blast_c = breed_last[:, :curr_hi].gather(1, pack_idx)

                alive[:, :curr_hi] = False
                alive[:, :new_hi] = new_alive
                ages[:, :new_hi] = torch.where(new_alive, ages_c, 0)
                birth_years[:, :new_hi] = torch.where(new_alive, byr_c, -1)
                sexes[:, :new_hi] = new_alive & sex_c
                mtdna[:, :new_hi] = torch.where(new_alive, mito_c, 0)
                sampled_flag[:, :new_hi] = new_alive & samp_c
                perm_id[:, :new_hi] = torch.where(new_alive, perm_c, -1)
                breed_last[:, :new_hi] = new_alive & blast_c
                next_slot = n_al.long()
                curr_hi = new_hi

            al = alive[:, :curr_hi]
            ag = ages[:, :curr_hi]
            sx = sexes[:, :curr_hi]
            bl = breed_last[:, :curr_hi]

            rand_surv = torch.rand((B, curr_hi), device=device)
            safe_ages = torch.clamp(ag - 1, 0, 29).long()
            thresholds = S_matrix[b_idx_full[:, :curr_hi], safe_ages]
            thresholds = torch.where(ag == 0, torch.ones_like(thresholds), thresholds)
            al &= (rand_surv <= thresholds) & (ag < 31)
            alive[:, :curr_hi] = al

            mature_f = al & sx & (ag >= first_breed)
            mature_m = al & (~sx) & (ag >= first_breed)
            total_males = mature_m.sum(dim=1)
            traj_breeders[:, yr - 1] = mature_f.sum(dim=1) + total_males

            bred_last = bl & mature_f
            skip_breed = bred_last & (torch.rand((B, curr_hi), device=device) > 0.1)
            breeding_f = mature_f & (~skip_breed) & (total_males.unsqueeze(1) > 0)
            breed_last[:, :curr_hi] = breeding_f

            clutch = torch.where(breeding_f, torch.randint(7, 15, (B, curr_hi), device=device), 0)
            num_newborns = clutch.sum(dim=1)

            stats_cpu = torch.stack([num_newborns.sum(), (next_slot + num_newborns).max()]).cpu()
            tot_pups_yr  = int(stats_cpu[0].item())
            next_hi_cand = int(stats_cpu[1].item())

            if tot_pups_yr > 0:
                mother_b, mother_slot = breeding_f.nonzero(as_tuple=True)
                pups_per_mother = clutch[mother_b, mother_slot]
                num_litters = len(mother_b)
                b_tot_m = total_males[mother_b]

                f1_rand = (torch.rand(num_litters, device=device) * b_tot_m.float()).long()
                f2_rand = (torch.rand(num_litters, device=device) * (b_tot_m.float() - 1.0)).long()
                f2_rand = torch.where(f2_rand >= f1_rand, f2_rand + 1, f2_rand)
                f2_rand = torch.where(b_tot_m >= 2, f2_rand, f1_rand)
                litter_mp = (torch.rand(num_litters, device=device) < 0.1) & (b_tot_m >= 2)

                m_perm_l = perm_id[mother_b, mother_slot]
                m_mito_l = mtdna[mother_b, mother_slot]

                litter_idx = torch.repeat_interleave(
                    torch.arange(num_litters, device=device),
                    pups_per_mother,
                    output_size=tot_pups_yr
                )
                pup_b      = mother_b[litter_idx]
                pup_m_perm = m_perm_l[litter_idx]
                pup_mtdna  = m_mito_l[litter_idx]
                f1_pup     = f1_rand[litter_idx]
                f2_pup     = f2_rand[litter_idx]
                mp_pup     = litter_mp[litter_idx]
                final_f_rand = torch.where(mp_pup & (torch.rand(tot_pups_yr, device=device) < 0.5), f2_pup, f1_pup)

                # O(nnz) father lookup without sorting max_pop
                m_b, m_slot = mature_m.nonzero(as_tuple=True)
                male_perm_flat = perm_id[m_b, m_slot]
                male_offset = total_males.cumsum(dim=0) - total_males
                pup_f_perm = male_perm_flat[male_offset[pup_b] + final_f_rand]

                batch_pup_start = num_newborns.cumsum(dim=0) - num_newborns
                pup_b_start = torch.repeat_interleave(batch_pup_start, num_newborns, output_size=tot_pups_yr)
                pup_local_idx = torch.arange(tot_pups_yr, device=device) - pup_b_start

                pup_ins_slot  = next_slot[pup_b] + pup_local_idx
                pup_perm      = next_perm_id[pup_b] + pup_local_idx
                raw_next_slot = next_slot + num_newborns
                next_perm_id  = next_perm_id + num_newborns
                sim_overflow |= (raw_next_slot > max_slots) | (next_perm_id > max_ped)
                next_slot     = raw_next_slot.clamp(max=max_slots)

                valid_ins = (pup_ins_slot < max_slots) & (pup_perm < max_ped)
                b_safe    = pup_b[valid_ins]
                slot_safe = pup_ins_slot[valid_ins]
                perm_safe = pup_perm[valid_ins]

                ped_father[b_safe, perm_safe] = pup_f_perm[valid_ins]
                ped_mother[b_safe, perm_safe] = pup_m_perm[valid_ins]

                alive[b_safe, slot_safe]        = True
                ages[b_safe, slot_safe]         = 0
                birth_years[b_safe, slot_safe]  = yr
                sexes[b_safe, slot_safe]        = torch.rand(len(b_safe), device=device) > 0.5
                mtdna[b_safe, slot_safe]        = pup_mtdna[valid_ins]
                perm_id[b_safe, slot_safe]      = perm_safe.to(torch.int32)
                breed_last[b_safe, slot_safe]   = False
                sampled_flag[b_safe, slot_safe] = False

                curr_hi = min(max(curr_hi, next_hi_cand), max_slots)

            al_now = alive[:, :curr_hi]
            ages[:, :curr_hi] = torch.where(al_now, ages[:, :curr_hi] + 1, ages[:, :curr_hi])
            just_mat_f = al_now & sexes[:, :curr_hi] & (ages[:, :curr_hi] == first_breed)
            breed_last[:, :curr_hi] = torch.where(
                just_mat_f,
                torch.rand((B, curr_hi), device=device) < breed_prop_t[0],
                breed_last[:, :curr_hi]
            )

            if yr in yr_strata:
                rand_w_yr = torch.rand((B, curr_hi), device=device)
                ag_now = ages[:, :curr_hi]
                sx_now = sexes[:, :curr_hi]
                sf_now = sampled_flag[:, :curr_hi]
                for target_sex, target_age, target_n, slot_offset in yr_strata[yr]:
                    valid_samp = al_now & (sx_now == target_sex) & (ag_now == target_age) & (~sf_now)
                    k_take = min(target_n, curr_hi)
                    rand_w = torch.where(valid_samp, rand_w_yr, neg_one_f)
                    top_vals, top_idx = torch.topk(rand_w, k_take, dim=1)
                    valid_k = top_vals > -0.5
                    sf_now.scatter_(1, top_idx, sf_now.gather(1, top_idx) | valid_k)

                    cur_perm = torch.where(valid_k, perm_id[:, :curr_hi].gather(1, top_idx), -1)
                    samp_perm[:, slot_offset : slot_offset + k_take] = cur_perm
                    samp_byr[:, slot_offset : slot_offset + k_take]  = birth_years[:, :curr_hi].gather(1, top_idx)
                    samp_mito[:, slot_offset : slot_offset + k_take] = mtdna[:, :curr_hi].gather(1, top_idx)
                sampled_flag[:, :curr_hi] = sf_now

        # Batched 3D kinship calculation across chunks of simulations
        S = total_samp_cap
        chunk_B = 64
        s_arange = torch.arange(S, device=device)
        upper_tri = s_arange.unsqueeze(1) < s_arange.unsqueeze(0)

        comp_d_batch  = torch.zeros((B, 9), dtype=torch.int32, device=device)
        match_d_batch = torch.zeros((B, 9), dtype=torch.int32, device=device)
        early_c_b = torch.zeros(B, dtype=torch.int32, device=device)
        early_m_b = torch.zeros(B, dtype=torch.int32, device=device)
        late_c_b  = torch.zeros(B, dtype=torch.int32, device=device)
        late_m_b  = torch.zeros(B, dtype=torch.int32, device=device)

        for c0 in range(0, B, chunk_B):
            c1 = min(B, c0 + chunk_B)
            cb = c1 - c0
            sp_id   = samp_perm[c0:c1]
            sp_val  = sp_id >= 0
            sp_safe = sp_id.clamp(min=0).long()
            pf_sub  = ped_father[c0:c1]
            pm_sub  = ped_mother[c0:c1]

            f_ids = torch.where(sp_val, pf_sub.gather(1, sp_safe), -1)
            m_ids = torch.where(sp_val, pm_sub.gather(1, sp_safe), -1)
            f_safe = f_ids.clamp(min=0).long()
            m_safe = m_ids.clamp(min=0).long()
            ff_ids = torch.where(f_ids >= 0, pf_sub.gather(1, f_safe), -1)
            fm_ids = torch.where(f_ids >= 0, pm_sub.gather(1, f_safe), -1)
            mf_ids = torch.where(m_ids >= 0, pf_sub.gather(1, m_safe), -1)
            mm_ids = torch.where(m_ids >= 0, pm_sub.gather(1, m_safe), -1)

            byr  = samp_byr[c0:c1].to(torch.int16)
            mito = samp_mito[c0:c1]

            pair_val   = sp_val.unsqueeze(2) & sp_val.unsqueeze(1) & upper_tri.unsqueeze(0)
            diff_mito  = mito.unsqueeze(2) != mito.unsqueeze(1)
            abs_d      = (byr.unsqueeze(1) - byr.unsqueeze(2)).abs()
            valid_pair = pair_val & diff_mito & (abs_d > 0) & (abs_d < 9)

            id1, id2 = sp_id.unsqueeze(2), sp_id.unsqueeze(1)
            f1, f2   = f_ids.unsqueeze(2), f_ids.unsqueeze(1)
            m1, m2   = m_ids.unsqueeze(2), m_ids.unsqueeze(1)

            is_pop  = (id1 == f2) | (id1 == m2) | (id2 == f1) | (id2 == m1)
            is_phsp = (f1 == f2) & (f1 >= 0) & (~is_pop)
            is_ggp1 = (id1 == ff_ids.unsqueeze(1)) | (id1 == fm_ids.unsqueeze(1)) | (id1 == mf_ids.unsqueeze(1)) | (id1 == mm_ids.unsqueeze(1))
            is_ggp2 = (id2 == ff_ids.unsqueeze(2)) | (id2 == fm_ids.unsqueeze(2)) | (id2 == mf_ids.unsqueeze(2)) | (id2 == mm_ids.unsqueeze(2))
            is_ggp  = (is_ggp1 | is_ggp2) & (~is_pop) & (~is_phsp)

            vp1 = (f1 >= 0) & (m1 >= 0)
            vp2 = (f2 >= 0) & (m2 >= 0)
            av1 = (((f1 == ff_ids.unsqueeze(1)) & (m1 == fm_ids.unsqueeze(1))) | ((f1 == mf_ids.unsqueeze(1)) & (m1 == mm_ids.unsqueeze(1)))) & vp1
            av2 = (((f2 == ff_ids.unsqueeze(2)) & (m2 == fm_ids.unsqueeze(2))) | ((f2 == mf_ids.unsqueeze(2)) & (m2 == mm_ids.unsqueeze(2)))) & vp2
            is_avunc = (av1 | av2) & (~is_pop) & (~is_phsp) & (~is_ggp)

            kin_raw = valid_pair & (is_phsp | is_ggp | is_avunc)
            matches = kin_raw & (torch.rand((cb, S, S), device=device) > float(hsp_false_neg))

            d_safe = torch.where(valid_pair, abs_d, 0).view(cb, -1).long()
            comp_d_batch[c0:c1].scatter_add_(1, d_safe, valid_pair.view(cb, -1).to(torch.int32))
            match_d_batch[c0:c1].scatter_add_(1, d_safe, matches.view(cb, -1).to(torch.int32))

            max_b = torch.maximum(byr.unsqueeze(2), byr.unsqueeze(1))
            early_c_b[c0:c1] = (valid_pair & (max_b <= 55)).sum(dim=(1, 2)).to(torch.int32)
            early_m_b[c0:c1] = (matches & (max_b <= 55)).sum(dim=(1, 2)).to(torch.int32)
            late_c_b[c0:c1]  = (valid_pair & (max_b > 55)).sum(dim=(1, 2)).to(torch.int32)
            late_m_b[c0:c1]  = (matches & (max_b > 55)).sum(dim=(1, 2)).to(torch.int32)

        s1 = sims_completed + B
        out_traj[sims_completed:s1]     = traj_breeders.cpu().numpy()
        out_comp[sims_completed:s1]     = comp_d_batch[:, 1:9].cpu().numpy()
        out_match[sims_completed:s1]    = match_d_batch[:, 1:9].cpu().numpy()
        out_early_c[sims_completed:s1]  = early_c_b.cpu().numpy()
        out_early_m[sims_completed:s1]  = early_m_b.cpu().numpy()
        out_late_c[sims_completed:s1]   = late_c_b.cpu().numpy()
        out_late_m[sims_completed:s1]   = late_m_b.cpu().numpy()
        out_overflow[sims_completed:s1] = sim_overflow.cpu().numpy()
        sims_completed = s1

    cols = {f'Yr_{i}': out_traj[:, i - 1] for i in range(1, n_yrs + 1)}
    cols['early_m']  = out_early_m
    cols['early_c']  = out_early_c
    cols['late_m']   = out_late_m
    cols['late_c']   = out_late_c
    cols['surv_A']   = survA_all.numpy()
    cols['overflow'] = out_overflow
    for d in range(1, 9):
        cols[f'comp_d_{d}']  = out_comp[:, d - 1]
        cols[f'match_d_{d}'] = out_match[:, d - 1]
    return pd.DataFrame(cols)
"
py_run_string(py_code)

# ------------------------------------------------------------------------------
# 2B. EMBEDDED TMB PSEUDO-LIKELIHOOD MODEL
# ------------------------------------------------------------------------------
cat("Compiling TMB pseudo-likelihood model...\n")
tmb_cpp_code <- "
#include <TMB.hpp>
template<class Type>
Type objective_function<Type>::operator() ()
{
  // the data
  DATA_SCALAR(fnr);       // false negative rate for half-sibs
  DATA_IVECTOR(c1);       // birth year of the first-born in each pair (0-indexed: 0..n_yrs-1)
  DATA_IVECTOR(c2);       // birth year of the second-born in each pair (0-indexed: 0..n_yrs-1)
  DATA_IVECTOR(phs);      // the count of half-sibs
  DATA_IVECTOR(not_phs);  // the count of non-half-sibs
  DATA_INTEGER(GR_flag);  // 1 means include growth rate in the model
  DATA_INTEGER(n_yrs);    // total number of years (60)
  DATA_INTEGER(t_start);  // 0-indexed start year for mean abundance (49 -> year 50)
  DATA_INTEGER(t_end);    // 0-indexed end year for mean abundance (59 -> year 60)

  // parameters on unconstrained link scales
  PARAMETER(log_Nm0);       // log initial (or constant) male adult abundance
  PARAMETER(gr);            // unbounded population growth rate (lambda = exp(gr))
  PARAMETER(logit_Sadult);  // logit adult male annual survival

  Type Nm0 = exp(log_Nm0);
  Type Sadult = invlogit(logit_Sadult);
  Type lambda = exp(gr);

  int NC = c1.size();
  int T = n_yrs;

  // vector for male abundance over time
  vector<Type> Nm(T);
  for (int t = 0; t < T; t++) {
    Nm(t) = GR_flag * (Nm0 * exp(gr * t)) + (1 - GR_flag) * Nm0;
  }

  // mean total breeder abundance (2 * male abundance) over sampling years 50..60
  Type Nm_mean = Type(0);
  for (int t = t_start; t <= t_end; t++) {
    Nm_mean += Nm(t);
  }
  Nm_mean /= Type(t_end - t_start + 1);
  Type Nbreed_mean = Type(2.0) * Nm_mean;
  Type log_Nbreed_mean = log(Nbreed_mean);

  vector<Type> P_PHS_vec(NC);
  Type nll = Type(0);

  for (int i = 0; i < NC; i++) {
    if (c2(i) >= T) error(\"bj index out of range\");
    if (c2(i) <= c1(i)) continue;

    Type H = (pow(Sadult, c2(i) - c1(i)) / Nm(c2(i))) * (Type(1.0) - fnr);
    P_PHS_vec(i) = H;

    // Safeguard upper bound of H during unconstrained optimization
    Type H_safe = CppAD::CondExpLt(H, Type(1.0 - 1e-12), H, Type(1.0 - 1e-12));
    nll -= phs(i) * log(H_safe + Type(1e-16)) + not_phs(i) * log(Type(1.0) - H_safe);
  }

  ADREPORT(Nbreed_mean);
  ADREPORT(log_Nbreed_mean);
  ADREPORT(Sadult);
  ADREPORT(lambda);

  return(nll);
}
"
tmb_file <- "ckmr_phsp_tmb.cpp"
if ("ckmr_phsp_tmb" %in% names(getLoadedDLLs())) {
  dyn.unload(TMB::dynlib("ckmr_phsp_tmb"))
}
writeLines(tmb_cpp_code, tmb_file)
tryCatch(
  TMB::compile(tmb_file),
  error = function(e) environment(TMB::compile)$compile.orig(tmb_file)
)
dyn.load(TMB::dynlib("ckmr_phsp_tmb"))

# ------------------------------------------------------------------------------
# 3. R HELPER & SIM FUNCTIONS
# ------------------------------------------------------------------------------
sim_ABC <- function(inputs){
  library(fishSim)
  library(ids)
  
  rbern <- function(p){
    runif(1)>(1-p)
  }
  
  which_mito<-function(id,indiv){
    which_row = which(indiv$Me==id)
    return(indiv$MitoHap[which_row])
  }
  
  sawfishMate <- function (indiv = makeFounders(), pups_per_fem_lo=7, pups_per_fem_hi=14,
                           prop_annual=0.1,osr = c(0.5, 0.5), yr = "-1", first_breed = 1,
                           multiple_pat = FALSE)
  {
    mothers <- subset(indiv, indiv[, 2] == "F" & indiv[, 8] >=
                        first_breed & is.na(indiv[, 6]))
    if (nrow(mothers) == 0)
      warning("There are no mature females in the population")
    fathers <- subset(indiv, indiv[, 2] == "M" & indiv[, 8] >=
                        first_breed & is.na(indiv[, 6]))
    if (nrow(fathers) == 0)
      warning("There are no mature males in the population")
    
    n_pot_mothers = nrow(mothers)
    Which_bred_last = which(mothers$BreedLast=="TRUE")
    Skip_ind = rbinom(length(Which_bred_last),1,1-prop_annual)
    Which_remove = Which_bred_last[which(Skip_ind==TRUE)]
    
    Skip_IDs = mothers[Which_remove,"Me"]
    if(length(Which_remove)>0)mothers <- mothers[-Which_remove,]
    NoSkip_IDs = mothers$Me
    
    indiv[which(indiv$Me %in% Skip_IDs),"BreedLast"]=FALSE
    indiv[which(indiv$Me %in% NoSkip_IDs),"BreedLast"]=TRUE
    
    clutch <- round(runif(nrow(mothers),pups_per_fem_lo-0.5,pups_per_fem_hi+0.5))
    
    sprog.m <- makeFounders(pop = 0)
    sprog.m[1,]=NA
    sprog.m[,'BreedLast']=NA
    sprog.m[,'MitoHap']=NA
    sprog.m=sprog.m[0,] 
    
    if (nrow(fathers) == 0) {
      warning(paste("There were no mature males. ",
                    nrow(mothers), " mature females did not produce offspring",
                    sep = ""))
      sprog <- makeFounders(pop = 0)
    }
    else if (nrow(fathers) > 0) {
      n.sprogs <- sum(clutch)
      sprog <- data.frame(Me = character(n.sprogs),
                          Sex = character(n.sprogs), Dad = character(n.sprogs),
                          Mum = character(n.sprogs), BirthY = integer(n.sprogs),
                          DeathY = integer(n.sprogs), Stock = integer(n.sprogs),
                          AgeLast = integer(n.sprogs), SampY = integer(n.sprogs), BreedLast=rep(NA,n.sprogs),
                          MitoHap=rep(NA,n.sprogs))
      ticker <- 1
      for (m in seq_len(nrow(mothers))) {
        
        if(is.na(clutch[m]) || clutch[m] < 1) next
        if (nrow(fathers) == 0) {
          warning(paste("All fathers are exhausted.", sep = ""))
        }
        else {
          sprog[ticker:(ticker + clutch[m] - 1), 4] <- mothers[m, 1]
          sprog[ticker:(ticker + clutch[m] - 1),"MitoHap"] <- mothers[m, "MitoHap"]
          if (multiple_pat == FALSE){
            sprog[ticker:(ticker + clutch[m] - 1), 3] <- fathers[sample(1:nrow(fathers),1), 1]
          }
          else if (multiple_pat == TRUE) {
            if (nrow(fathers) >=2) {
              I_mp = rbinom(1,1,0.1)
              if(I_mp==0){
                sprog[ticker:(ticker + clutch[m] - 1), 3] <- fathers[sample(1:nrow(fathers),1), 1]
              }
              else{
                father_IDs = fathers$Me[sample(1:nrow(fathers),2)]
                sprog[ticker:(ticker + clutch[m] - 1), 3] <- father_IDs[sample(c(1:2),clutch[m],replace=TRUE)]
              }
            }
            else { 
              sprog[ticker:(ticker + clutch[m] - 1), 3] <- fathers[sample(1:nrow(fathers),1), 1]
            }
          }
          ticker <- ticker + clutch[m]
        }
      }
    }
    sprog <- sprog[!is.na(sprog[, 3]), , drop = FALSE]
    if(nrow(sprog)>0){
      sprog[, 1] <- uuid(n = nrow(sprog), drop_hyphens = TRUE)
      sprog[, 2] <- sample(c("M", "F"), nrow(sprog), TRUE, prob = osr)
      sprog[, 5] <- c(rep(yr, nrow(sprog)))
      sprog[, 6] <- c(rep(NA, nrow(sprog)))
      sprog[, 7] <- as.integer(0)
      sprog[, 8] <- c(rep(0, nrow(sprog)))
      sprog[, 9] <- c(rep(NA, nrow(sprog)))
      sprog[,10] <- FALSE
      sprog.m <- rbind(sprog.m, sprog)
    }
    names(sprog.m) <- names(indiv)
    indiv <- rbind(indiv, sprog.m)
    return(indiv)
  }
  
  N_init=inputs$N_init
  phi0=1-inputs$curMort[1]
  Age_props = Re(eigen(inputs$L)$vectors[,1]/sum(eigen(inputs$L)$vectors[,1])) 
  
  archive <- make_archive()
  archive[1,]=NA
  archive[,'BreedLast']=NA
  archive[,'MitoHap']=sample(as.character(c(1:length(inputs$Const$Mito_props))),size=nrow(archive),replace=TRUE,prob=inputs$Const$Mito_props)
  archive=archive[0,] 
  
  indiv = suppressMessages(makeFounders(pop=inputs$N_init,osr=c(0.5,0.5),stocks=1,minAge=1,maxAge=31,survCurv=Age_props))
  indiv$BreedLast = NA
  indiv$MitoHap = sample(as.character(c(1:length(inputs$Const$Mito_props))),size=nrow(indiv),replace=TRUE,prob=inputs$Const$Mito_props)
  
  Which_mature_fem = which(indiv$Sex=="F" & indiv$AgeLast>=inputs$Const$first_breed)
  First_breed_prop = inputs$Breed_prop[indiv[Which_mature_fem,"AgeLast"]-inputs$Const$first_breed+1]
  indiv$BreedLast[Which_mature_fem] = sapply(First_breed_prop,rbern)
  
  flag_ABC=0
  for(iyr in 1:inputs$Const$n_yrs){
    if(flag_ABC==0){
      indiv <- mort(indiv = indiv, type = "age", ageMort = c(0,inputs$curMort), year = iyr,maxAge=inputs$Const$n_ages)
      archive <- archive_dead(indiv = indiv, archive = archive)
      indiv <- remove_dead(indiv = indiv)
      if(nrow(indiv)>0){
        inputs$Const$Nb_ts[iyr,1] = sum(indiv$AgeLast >= inputs$Const$first_breed & indiv$Sex=="F")
        inputs$Const$Nb_ts[iyr,2] = sum(indiv$AgeLast >= inputs$Const$first_breed & indiv$Sex=="M")
        
        indiv <- sawfishMate(indiv = indiv, pups_per_fem_lo = inputs$Const$pups_per_fem_lo, pups_per_fem_hi = inputs$Const$pups_per_fem_hi,
                             first_breed=inputs$Const$first_breed,yr = iyr,multiple_pat=inputs$multiple_pat)
        indiv <- birthdays(indiv = indiv)
        
        Just_matured_F = which(indiv$Sex == "F" & indiv$AgeLast == inputs$Const$first_breed)
        if(length(Just_matured_F) > 0) {
          indiv$BreedLast[Just_matured_F] = sapply(rep(inputs$Breed_prop[1], length(Just_matured_F)), rbern)
        }
        
        first_yr_sample = min(inputs$Const$N_yrs_sample)
        n_yrs_sample=dim(inputs$Const$Samples_per_year)[1]
        max_age_sample=dim(inputs$Const$Samples_per_year)[3]
        Sexes = c("F","M")
        if(iyr %in% inputs$Const$N_yrs_sample){
          cur_yr = iyr-first_yr_sample+1
          for(is in 1:2){
            for(ia in 1:max_age_sample){
              if(inputs$Const$Samples_per_year[cur_yr,is,ia]>0){
                Cur_which = which(indiv$Sex==Sexes[is] & indiv$AgeLast==ia & is.na(indiv$SampY)==TRUE)
                if(length(Cur_which)>0){ 
                  n_samp = min(length(Cur_which), inputs$Const$Samples_per_year[cur_yr, is, ia])
                  Which_sample = sample(c(1:length(Cur_which)), n_samp)
                  indiv[Cur_which[Which_sample],"SampY"]=iyr
                }
              }
            }
          }
        }
      }
      else flag_ABC=1
    }
  }
  
  if(flag_ABC==0){
    indiv=rbind(archive,indiv)
    Kin <- quickin(indiv,max_gen=2)
    
    POPs = Kin[["POP"]]
    if(is.null(POPs)) POPs <- matrix(nrow=0, ncol=2) 
    
    PHSPs = Kin[["PatHSP"]]
    if(is.null(PHSPs)) PHSPs <- matrix(nrow=0, ncol=2)
    
    FTPs = Kin[["FTP"]]
    if(is.null(FTPs)) FTPs <- matrix(nrow=0, ncol=2)
    
    GGPs = Kin[["GGP"]]
    if(is.null(GGPs)) GGPs <- matrix(nrow=0, ncol=2)
    
    if(nrow(PHSPs)>0){
      Mito1 = unlist(sapply(PHSPs[,1],which_mito,indiv=indiv))
      Mito2 = unlist(sapply(PHSPs[,2],which_mito,indiv=indiv))
      Which_equal = which(Mito1==Mito2)
      if(length(Which_equal)>0){
        PHSPs = PHSPs[-Which_equal, , drop = FALSE]
      }
      
      if(nrow(PHSPs) > 0) {
        b1 = indiv$BirthY[match(PHSPs[,1], indiv$Me)]
        b2 = indiv$BirthY[match(PHSPs[,2], indiv$Me)]
        PHSPs = PHSPs[b1 != b2, , drop = FALSE]
      }
    }
    
    if(nrow(FTPs)>0){
      Mito1 = sapply(FTPs[,1],which_mito,indiv=indiv)
      Mito2 = sapply(FTPs[,2],which_mito,indiv=indiv)
      MitoMatch = (Mito1==Mito2)
      Which_match = which(MitoMatch==FALSE)
      if(length(MitoMatch)>0) {
        FTPs = FTPs[Which_match, , drop=FALSE]
        if(nrow(FTPs) > 0) {
          b1 = indiv$BirthY[match(FTPs[,1], indiv$Me)]
          b2 = indiv$BirthY[match(FTPs[,2], indiv$Me)]
          FTPs = FTPs[b1 != b2, , drop = FALSE]
          PHSPs = rbind(PHSPs, FTPs)
        }
      }
    }
    
    if(nrow(GGPs)>0){
      Mito1 = sapply(GGPs[,1],which_mito,indiv=indiv)
      Mito2 = sapply(GGPs[,2],which_mito,indiv=indiv)
      MitoMatch = (Mito1==Mito2)
      Which_match = which(MitoMatch==FALSE)
      if(length(MitoMatch)>0) {
        GGPs = GGPs[Which_match, , drop=FALSE]
        if(nrow(GGPs) > 0) {
          b1 = indiv$BirthY[match(GGPs[,1], indiv$Me)]
          b2 = indiv$BirthY[match(GGPs[,2], indiv$Me)]
          GGPs = GGPs[b1 != b2, , drop = FALSE]
          PHSPs = rbind(PHSPs, GGPs)
        }
      }
    }
    
    n_comp_PHSP_bibj = n_match_PHSP_bibj=prop_PHSP_bibj=matrix(0,inputs$Const$n_yrs,inputs$Const$n_yrs)
    
    if(nrow(PHSPs)>0){
      I_detect = rbinom(nrow(PHSPs),1,1-inputs$Const$hsp_false_neg)
      n_detect = sum(I_detect)
      if(n_detect>0){
        Which_detect = which(I_detect==1)
        for(i in 1:n_detect){
          indiv1 = indiv[which(indiv[,1]==PHSPs[Which_detect[i],1]),]
          indiv2 = indiv[which(indiv[,1]==PHSPs[Which_detect[i],2]),]
          
          FIRST = (indiv1$BirthY <= indiv2$BirthY)
          if(FIRST){
            p_by = indiv1$BirthY
            o_by = indiv2$BirthY
          }
          else{
            p_by = indiv2$BirthY
            o_by = indiv1$BirthY
          }
          if(p_by!=o_by)n_match_PHSP_bibj[p_by,o_by]=n_match_PHSP_bibj[p_by,o_by]+1
        }
      }
    }
    
    Sampled = indiv[is.na(indiv$SampY)==FALSE,]
    n_indiv = nrow(Sampled)
    if(n_indiv>1){
      for(i1 in 1:(n_indiv-1)){
        for(i2 in (i1+1):n_indiv){
          born_diff = Sampled$BirthY[i1] - Sampled$BirthY[i2]
          if(born_diff<0){ 
            p_by = Sampled$BirthY[i1]
            p_sy = Sampled$SampY[i1]
            p_sex = (Sampled$Sex[i1]=="M")+1 
            o_by = Sampled$BirthY[i2]
          }
          else{
            if(born_diff>0){ 
              p_by = Sampled$BirthY[i2]
              p_sy = Sampled$SampY[i2]
              p_sex = (Sampled$Sex[i2]=="M")+1 
              o_by = Sampled$BirthY[i1]
            }
          }
          if(born_diff!=0){
            mito_match = (Sampled$MitoHap[i1]==Sampled$MitoHap[i2])
            if(mito_match==FALSE) n_comp_PHSP_bibj[p_by,o_by]=n_comp_PHSP_bibj[p_by,o_by]+1
          }
        }
      }
    }
  }
  if(flag_ABC==1)return(NA)
  else return(list("n_match_PHSP_bibj"=n_match_PHSP_bibj,"n_comp_PHSP_bibj"=n_comp_PHSP_bibj,
                   "N_tas"=inputs$Const$N_tas, "Nb_ts"=inputs$Const$Nb_ts))
}

get_ABC_summaries <- function(n_match_PHSP_bibj, n_comp_PHSP_bibj) {
  delta_mat <- col(n_comp_PHSP_bibj) - row(n_comp_PHSP_bibj)
  C_d <- numeric(8)
  n_d <- numeric(8)
  for (d in 1:8) {
    mask_d <- (delta_mat == d)
    C_d[d] <- sum(n_match_PHSP_bibj[mask_d])
    n_d[d] <- sum(n_comp_PHSP_bibj[mask_d])
  }
  
  n_18 <- sum(n_d)
  if (n_18 <= 0) {
    return(data.frame(u1 = NA_real_, u2 = NA_real_, u3 = NA_real_, u4 = NA_real_))
  }
  
  C_18 <- sum(C_d)
  d_bar_n <- sum((1:8) * n_d) / n_18
  
  # u1: continuity-smoothed overall log kin-pair rate (0 < d < 9)
  u1 <- log((C_18 + 0.5) / n_18)
  
  # u2: shrinkage centered mean match lag
  u2 <- (sum((1:8) * C_d) + 2.0 * d_bar_n) / (C_18 + 2.0) - d_bar_n
  
  # u3: pooled long-lag (4..8) vs short-lag (1..3) log-rate decay
  u3 <- log((sum(C_d[4:8]) + 0.5) / max(sum(n_d[4:8]), 1)) -
        log((sum(C_d[1:3]) + 0.5) / max(sum(n_d[1:3]), 1))
  
  # u4: early (later birth year <= 55) vs late (later birth year > 55) log-rate trend
  o_by_mat <- col(n_comp_PHSP_bibj)
  valid_lag <- (delta_mat >= 1L) & (delta_mat <= 8L)
  early_idx <- valid_lag & (o_by_mat <= 55L)
  late_idx  <- valid_lag & (o_by_mat > 55L)
  
  early_m <- sum(n_match_PHSP_bibj[early_idx])
  early_c <- sum(n_comp_PHSP_bibj[early_idx])
  late_m  <- sum(n_match_PHSP_bibj[late_idx])
  late_c  <- sum(n_comp_PHSP_bibj[late_idx])
  
  u4 <- log((early_m + 0.5) / max(early_c, 1)) -
        log((late_m + 0.5) / max(late_c, 1))
  
  data.frame(u1 = u1, u2 = u2, u3 = u3, u4 = u4)
}

w_quantile <- function(x, w, probs) {
  ord <- order(x)
  x <- x[ord]
  w <- w[ord] / sum(w[ord])
  cw <- cumsum(w)
  sapply(probs, function(p) x[which(cw >= p)[1]])
}

sum_sq_lambda <- function(par,N){
  lambda = exp(par[1])
  N0 = exp(par[2])
  n_yrs = length(N)
  Nvec = rep(0,n_yrs)
  Nvec[1]=N0
  for(iyr in 2:n_yrs)Nvec[iyr]=Nvec[iyr-1]*lambda
  sum((Nvec-N)^2)
}

fit_TMB_CKMR <- function(n_match_PHSP_bibj, n_comp_PHSP_bibj, fnr, n_yrs = 60, N_init_guess = 500,
                         min_delta = 1L, max_delta = 8L) {
  delta_mat <- col(n_comp_PHSP_bibj) - row(n_comp_PHSP_bibj)
  idx <- which(n_comp_PHSP_bibj > 0 & delta_mat >= min_delta & delta_mat <= max_delta, arr.ind = TRUE)
  if (nrow(idx) < 3) return(NULL)
  
  c1 <- as.integer(idx[, 1] - 1L)
  c2 <- as.integer(idx[, 2] - 1L)
  phs <- as.integer(n_match_PHSP_bibj[idx])
  not_phs <- as.integer(n_comp_PHSP_bibj[idx] - n_match_PHSP_bibj[idx])
  
  tmb_data <- list(
    fnr = as.numeric(fnr),
    c1 = c1,
    c2 = c2,
    phs = phs,
    not_phs = not_phs,
    GR_flag = 1L,
    n_yrs = as.integer(n_yrs),
    t_start = 49L,
    t_end = 59L
  )
  
  tmb_params <- list(
    log_Nm0 = log(max(N_init_guess * 0.25, 10)),
    gr = 0.0,
    logit_Sadult = qlogis(0.7)
  )
  
  res <- tryCatch({
    obj <- TMB::MakeADFun(data = tmb_data, parameters = tmb_params, DLL = "ckmr_phsp_tmb", silent = TRUE)
    opt <- nlminb(obj$par, obj$fn, obj$gr,
                  lower = c(log(1), -0.5, qlogis(0.05)),
                  upper = c(log(1e7), 0.5, qlogis(0.999)))
    if (opt$convergence != 0) return(NULL)
    
    sdr <- TMB::sdreport(obj)
    sdr_sum <- summary(sdr, "report")
    
    est_Nbreed     <- sdr_sum["Nbreed_mean", "Estimate"]
    se_Nbreed      <- sdr_sum["Nbreed_mean", "Std. Error"]
    est_log_Nbreed <- sdr_sum["log_Nbreed_mean", "Estimate"]
    se_log_Nbreed  <- sdr_sum["log_Nbreed_mean", "Std. Error"]
    est_Sadult     <- sdr_sum["Sadult", "Estimate"]
    se_Sadult      <- sdr_sum["Sadult", "Std. Error"]
    est_lambda     <- sdr_sum["lambda", "Estimate"]
    se_lambda      <- sdr_sum["lambda", "Std. Error"]
    
    z90 <- qnorm(0.95) # 1.644854 for 90% CI
    
    # Lognormal 90% CI for abundance; Wald 90% CI for survival and lambda
    ci_lo <- c(exp(est_log_Nbreed - z90 * se_log_Nbreed),
               est_Sadult - z90 * se_Sadult,
               est_lambda - z90 * se_lambda)
    ci_hi <- c(exp(est_log_Nbreed + z90 * se_log_Nbreed),
               est_Sadult + z90 * se_Sadult,
               est_lambda + z90 * se_lambda)
    
    ests <- c(est_Nbreed, est_Sadult, est_lambda)
    ses  <- c(se_Nbreed, se_Sadult, se_lambda)
    cvs  <- ses / ests
    
    # Per-replicate Pearson chi-square dispersion across cohort-pair cells (diagnostic)
    Nm0_hat <- exp(opt$par[1])
    gr_hat  <- opt$par[2]
    S_hat   <- plogis(opt$par[3])
    n_tot   <- phs + not_phs
    H_hat   <- pmin(pmax((S_hat^(c2 - c1) / (Nm0_hat * exp(gr_hat * c2))) * (1 - fnr), 1e-15), 1 - 1e-12)
    df_res  <- max(length(phs) - 3L, 1L)
    pearson_chat <- sum((phs - n_tot * H_hat)^2 / (n_tot * H_hat * (1 - H_hat))) / df_res
    
    list(
      ests = ests,
      ses = ses,
      cvs = cvs,
      ci_lo = ci_lo,
      ci_hi = ci_hi,
      est_log_Nbreed = est_log_Nbreed,
      se_log_Nbreed = se_log_Nbreed,
      pearson_chat = pearson_chat
    )
  }, error = function(e) {
    NULL
  })
  
  return(res)
}

safe_save_image <- function(file, backup_file = NULL, max_retries = 5, wait_sec = 2) {
  for (attempt in 1:max_retries) {
    saved <- tryCatch({
      save.image(file = file)
      TRUE
    }, error = function(e) {
      cat(sprintf("  [!] Warning: save.image() failed on attempt %d/%d (%s). Retrying in %d sec...\n",
                  attempt, max_retries, conditionMessage(e), wait_sec))
      Sys.sleep(wait_sec)
      FALSE
    })
    if (saved) return(invisible(TRUE))
  }
  if (!is.null(backup_file)) {
    cat(sprintf("  [!] All %d attempts failed for '%s'. Saving to backup file '%s' instead.\n",
                max_retries, file, backup_file))
    tryCatch({
      save.image(file = backup_file)
    }, error = function(e) {
      cat(sprintf("  [!] Backup save to '%s' also failed: %s\n", backup_file, conditionMessage(e)))
    })
  } else {
    cat(sprintf("  [!] All %d attempts failed for '%s'. Continuing simulation without saving.\n",
                max_retries, file))
  }
  return(invisible(FALSE))
}

# ------------------------------------------------------------------------------
# 4. MULTI-SCENARIO SIMULATION LOOP
# ------------------------------------------------------------------------------
for (isc in 1:nrow(scenarios_df)) {
  sc <- scenarios_df[isc, ]
  sc_name <- sc$sc_name
  cat(sprintf("\n#######################################################\n"))
  cat(sprintf("SCENARIO %d/%d: %s (N_init=%d, FNR=%.2f, misspec=%s, dynamic max_pop/batch)\n",
              isc, nrow(scenarios_df), sc_name, sc$N_init, sc$fnr, sc$misspec))
  cat(sprintf("#######################################################\n"))
  
  # Configure scenario-specific true population inputs
  Const_sc <- Const
  Const_sc$hsp_false_neg <- sc$fnr
  
  if (sc$misspec) {
    curMort_sc <- ageMort_misspec
    L_sc <- L_misspec
    true_surv_mult_sc <- surv_mult_all
    true_Sadult_sc <- 0.94 * surv_mult_all
  } else {
    curMort_sc <- ageMort
    L_sc <- L
    true_surv_mult_sc <- surv_mult
    true_Sadult_sc <- 0.94 * surv_mult
  }
  
  inputs_true_sc <- list(N_inits = sc$N_init, curMort = curMort_sc, prop_annual = prop_annual,
                         Breed_prop = Breed_prop[, 1], multiple_pat = TRUE, L = L_sc, Const = Const_sc)
  
  N_breed_sim     = matrix(NA, n_sim, n_yrs)
  Lambda_realized = rep(NA, n_sim)
  Par_abc_i       = vector("list", n_sim)
  
  # Truth matrices: ABC compares [Nbreed_mean, surv_mult, lambda]; TMB compares [Nbreed_mean, Sadult, lambda]
  Truth_ABC_i = matrix(NA, n_sim, 3)
  Truth_TMB_i = matrix(NA, n_sim, 3)
  
  ABC_Mode_Bias   = ABC_Mode_MSE   = ABC_Mode_CV   = matrix(NA, n_sim, 3)
  ABC_Median_Bias = ABC_Median_MSE = ABC_Median_CV = matrix(NA, n_sim, 3)
  ABC_Post_Mode   = ABC_Post_Median = ABC_CI_lo = ABC_CI_hi = matrix(NA, n_sim, 3)
  ABC_Cover = matrix(0, n_sim, 3)
  
  TMB_Bias = TMB_MSE = TMB_CV = matrix(NA, n_sim, 3)
  TMB_Cover = matrix(NA, n_sim, 3)
  TMB_Ests = TMB_SEs = TMB_Zscore = TMB_CI_lo = TMB_CI_hi = matrix(NA, n_sim, 3)
  TMB_Pearson_chat = rep(NA_real_, n_sim)
  
  for (isim in 1:n_sim) {
    cat(paste("\n=======================================================\n"))
    cat(paste(sc_name, "- isim", isim, "\n"))
    
    set.seed(initial.seed + isc * 10000 + isim)
    
    valid_true_pop = FALSE
    while (!valid_true_pop) {
      True_pop = sim_ABC(inputs_true_sc)
      if (!is.null(True_pop) && !all(is.na(True_pop))) {
        Stats_true <- get_ABC_summaries(True_pop$n_match_PHSP_bibj, True_pop$n_comp_PHSP_bibj)
        if (!any(is.na(Stats_true))) {
          valid_true_pop = TRUE
        } else {
          cat("  [!] True population went extinct prior to sampling (0 valid comparisons). Re-rolling...\n")
        }
      }
    }
    
    N_breed = apply(True_pop$Nb_ts, 1, 'sum')
    N_breed_sim[isim, ] = N_breed
    lam_mod <- nlminb(c(0, log(100)), sum_sq_lambda, N = N_breed)
    Lambda_realized[isim] = exp(lam_mod$par[1])
    Nbreed_mean = mean(N_breed[50:60])
    
    Truth_ABC = c(Nbreed_mean, true_surv_mult_sc, Lambda_realized[isim])
    Truth_TMB = c(Nbreed_mean, true_Sadult_sc, Lambda_realized[isim])
    Truth_ABC_i[isim, ] = Truth_ABC
    Truth_TMB_i[isim, ] = Truth_TMB
    
    # --- TMB Maximum Pseudo-Likelihood Estimation (0 < delta < 9) ---
    cat("Fitting TMB Pseudo-Likelihood model (0 < delta < 9)...\n")
    tmb_fit <- fit_TMB_CKMR(True_pop$n_match_PHSP_bibj, True_pop$n_comp_PHSP_bibj,
                            fnr = sc$fnr, n_yrs = n_yrs, N_init_guess = sc$N_init,
                            min_delta = 1L, max_delta = 8L)
    if (!is.null(tmb_fit)) {
      TMB_Ests[isim, ]  <- tmb_fit$ests
      TMB_SEs[isim, ]   <- tmb_fit$ses
      TMB_CI_lo[isim, ] <- tmb_fit$ci_lo
      TMB_CI_hi[isim, ] <- tmb_fit$ci_hi
      TMB_Bias[isim, ]  <- (tmb_fit$ests - Truth_TMB) / Truth_TMB
      TMB_MSE[isim, ]  <- (tmb_fit$ests - Truth_TMB)^2
      TMB_CV[isim, ]   <- tmb_fit$cvs
      TMB_Pearson_chat[isim] <- tmb_fit$pearson_chat
      
      # Standardized errors on the CI scale (log scale for abundance; natural scale for survival and lambda)
      # Used to compute implied variance inflation factor: ((quantile(|Z|, 0.90) / qnorm(0.95))^2)
      TMB_Zscore[isim, ] <- c(
        (tmb_fit$est_log_Nbreed - log(Truth_TMB[1])) / tmb_fit$se_log_Nbreed,
        (tmb_fit$ests[2] - Truth_TMB[2]) / tmb_fit$ses[2],
        (tmb_fit$ests[3] - Truth_TMB[3]) / tmb_fit$ses[3]
      )
      
      for (ipar in 1:3) {
        if (!is.na(tmb_fit$ci_lo[ipar]) && !is.na(tmb_fit$ci_hi[ipar])) {
          TMB_Cover[isim, ipar] <- as.numeric(Truth_TMB[ipar] >= tmb_fit$ci_lo[ipar] &&
                                                Truth_TMB[ipar] <= tmb_fit$ci_hi[ipar])
        }
      }
    } else {
      cat("  [!] TMB (0 < delta < 9) optimization failed to converge for this simulation.\n")
    }
    
    # --- ABC GPU Reference Table & Inference ---
    cat("Generating ABC Reference Table via PyTorch...\n")
    abc_df <- py$generate_abc_reference_table(n_sims = as.integer(n_ABC_sims), 
                                              surv_m = Surv_M, 
                                              breed_prop_init = Breed_prop[, 1], 
                                              mito_props = Mito_props,
                                              samp_targets = samp_targets_array,
                                              batch_size = as.integer(gpu_batch_size_cap),
                                              memory_budget = as.integer(gpu_memory_budget),
                                              n_init_lo = as.numeric(sc$n_init_lo),
                                              n_init_hi = as.numeric(sc$n_init_hi),
                                              hsp_false_neg = as.numeric(sc$fnr))
    
    m8_mat  <- as.matrix(abc_df[, paste0("match_d_", 1:8)])
    c8_mat  <- as.matrix(abc_df[, paste0("comp_d_", 1:8)])
    n18_vec <- rowSums(c8_mat)
    
    # Exclude only GPU buffer overflows or extinct trajectories with 0 comparisons (no match cap)
    valid_abc <- which(abc_df$overflow == 0 & n18_vec > 0)
    if (length(valid_abc) < 20) {
      cat("\n[!] ERROR: Fewer than 20 valid non-extinct ABC simulations. Saving debug workspace.\n")
      save.image(file = paste0("ABC_ERROR_", sc_name, "_isim_", isim, ".RData"))
      next
    }
    
    m8_sub <- m8_mat[valid_abc, , drop = FALSE]
    c8_sub <- c8_mat[valid_abc, , drop = FALSE]
    C18_sub <- rowSums(m8_sub)
    n18_sub <- n18_vec[valid_abc]
    d_bar_n_sub <- as.numeric(c8_sub %*% (1:8)) / n18_sub
    
    u1_sub <- log((C18_sub + 0.5) / n18_sub)
    u2_sub <- (as.numeric(m8_sub %*% (1:8)) + 2.0 * d_bar_n_sub) / (C18_sub + 2.0) - d_bar_n_sub
    u3_sub <- log((rowSums(m8_sub[, 4:8, drop = FALSE]) + 0.5) / pmax(rowSums(c8_sub[, 4:8, drop = FALSE]), 1)) -
              log((rowSums(m8_sub[, 1:3, drop = FALSE]) + 0.5) / pmax(rowSums(c8_sub[, 1:3, drop = FALSE]), 1))
    u4_sub <- log((abc_df$early_m[valid_abc] + 0.5) / pmax(abc_df$early_c[valid_abc], 1)) -
              log((abc_df$late_m[valid_abc] + 0.5) / pmax(abc_df$late_c[valid_abc], 1))
    
    br_cols <- paste0("Yr_", 50:60)
    Nbreed_resp <- rowMeans(as.matrix(abc_df[valid_abc, br_cols]))
    Sa_resp     <- abc_df$surv_A[valid_abc]
    
    ABC_pars_filtered <- cbind(Nbreed_resp, Sa_resp)
    if (isim == 1) {
      Par_abc_i[[isim]] <- ABC_pars_filtered
    }
    
    logit <- function(x) log(x / (1 - x))
    abc_fp_df <- data.frame(
      log_Nbreed = log(pmax(Nbreed_resp, 0.5)),
      logit_Sa   = logit(Sa_resp),
      u1 = u1_sub,
      u2 = u2_sub,
      u3 = u3_sub,
      u4 = u4_sub
    )
    
    Nbreed_mod  <- lm(log_Nbreed ~ ns(u1, df = 4) + ns(u2, df = 2) + u4, data = abc_fp_df)
    Sa_mult_mod <- lm(logit_Sa ~ ns(u2, df = 3) + ns(u3, df = 3) + ns(u4, df = 3), data = abc_fp_df)
    
    Predict_abc_Nbreed <- predict(Nbreed_mod)
    Predict_abc_Sa     <- predict(Sa_mult_mod)
    
    Predict_true_Nbreed <- as.numeric(predict(Nbreed_mod, newdata = Stats_true))
    Predict_true_Sa     <- as.numeric(predict(Sa_mult_mod, newdata = Stats_true))
    
    n_conv <- length(Predict_abc_Nbreed)
    weighted_SSQ <- matrix(0, n_conv, 2)
    weighted_SSQ[, 1] <- (Predict_true_Nbreed - Predict_abc_Nbreed)^2
    weighted_SSQ[, 2] <- (Predict_true_Sa - Predict_abc_Sa)^2
    for (ipar in 1:2) weighted_SSQ[, ipar] <- weighted_SSQ[, ipar] / median(weighted_SSQ[, ipar], na.rm = TRUE)
    
    Compound_SSQ <- rowSums(weighted_SSQ)
    
    Which_valid_ssq <- which(!is.na(Compound_SSQ) & !is.nan(Compound_SSQ))
    if (length(Which_valid_ssq) == 0) {
      cat("\n[!] ERROR: No valid simulations passed SSQ criteria (All NaN/NA). Saving debug workspace.\n")
      save.image(file = paste0("ABC_ERROR_", sc_name, "_isim_", isim, ".RData"))
      next
    }
    
    quant_ssq <- quantile(Compound_SSQ[Which_valid_ssq], abc_quantile)
    acc_idx <- Which_valid_ssq[which(Compound_SSQ[Which_valid_ssq] <= quant_ssq)]
    
    if (length(acc_idx) > 0) {
      # Epanechnikov kernel weights on Euclidean distance sqrt(Compound_SSQ)
      kern_w <- pmax(1e-8, 1.0 - Compound_SSQ[acc_idx] / max(quant_ssq, 1e-12))
      w_norm <- kern_w / sum(kern_w)
      
      # Beaumont et al. (2002) local-linear regression adjustment on unconstrained link scales
      X_loc <- cbind(1.0,
                     Predict_abc_Nbreed[acc_idx] - Predict_true_Nbreed,
                     Predict_abc_Sa[acc_idx] - Predict_true_Sa)
      fit_loc_N  <- lm.wfit(X_loc, log(pmax(ABC_pars_filtered[acc_idx, 1], 0.5)), w = w_norm)
      adj_Nbreed <- exp(fit_loc_N$coefficients[1] + fit_loc_N$residuals)
      
      fit_loc_Sa <- lm.wfit(X_loc, logit(ABC_pars_filtered[acc_idx, 2]), w = w_norm)
      adj_Sa     <- plogis(fit_loc_Sa$coefficients[1] + fit_loc_Sa$residuals)
      
      Ests_FP <- cbind(adj_Nbreed, adj_Sa, 0)
      for (irow in 1:nrow(Ests_FP)) {
        Surv_Z_isim = c(0.87, 0.87, 0.89, 0.90, 0.91, 0.92, 0.92, rep(0.93, 5), rep(0.94, 18), 0)
        Surv_Z_isim[7:30] = Surv_Z_isim[7:30] * Ests_FP[irow, 2]
        L_isim = matrix(0, max_age + 1, max_age + 1)
        L_isim[1, (first_breed + 1):max_age] = Surv_Z_isim[(first_breed + 1):max_age] * eq_breed_prob * 10.5 * 0.5
        L_isim[2, 1] = Surv_Z_isim[1]
        for (i in 1:29) {
          L_isim[i + 2, i + 1] = Surv_Z_isim[i + 1]
        }
        Ests_FP[irow, 3] = Re(eigen(L_isim)$values[1])
      }
      
      Post_modes   = rep(0, 3)
      Post_medians = rep(0, 3)
      for (ipar in 1:3) {
        kde = suppressWarnings(density(Ests_FP[, ipar], weights = w_norm))
        Post_modes[ipar]   <- kde$x[which.max(kde$y)]
        Post_medians[ipar] <- w_quantile(Ests_FP[, ipar], w_norm, 0.50)
        q_lo <- w_quantile(Ests_FP[, ipar], w_norm, 0.05)
        q_hi <- w_quantile(Ests_FP[, ipar], w_norm, 0.95)
        ABC_CI_lo[isim, ipar] <- q_lo
        ABC_CI_hi[isim, ipar] <- q_hi
        if (Truth_ABC[ipar] > q_lo & Truth_ABC[ipar] < q_hi) {
          ABC_Cover[isim, ipar] = 1
        }
        w_mean <- sum(w_norm * Ests_FP[, ipar])
        w_sd   <- sqrt(sum(w_norm * (Ests_FP[, ipar] - w_mean)^2))
        ABC_Mode_CV[isim, ipar]   = w_sd / Post_modes[ipar]
        ABC_Median_CV[isim, ipar] = w_sd / Post_medians[ipar]
      }
      
      ABC_Post_Mode[isim, ]   = Post_modes
      ABC_Post_Median[isim, ] = Post_medians
      ABC_Mode_Bias[isim, ]   = (Post_modes - Truth_ABC) / Truth_ABC
      ABC_Mode_MSE[isim, ]    = (Post_modes - Truth_ABC)^2
      ABC_Median_Bias[isim, ] = (Post_medians - Truth_ABC) / Truth_ABC
      ABC_Median_MSE[isim, ]  = (Post_medians - Truth_ABC)^2
    }
    
    All_results[[sc_name]] <- list(
      scenario         = sc,
      N_breed_sim      = N_breed_sim,
      Lambda_realized  = Lambda_realized,
      Truth_ABC_i      = Truth_ABC_i,
      Truth_TMB_i      = Truth_TMB_i,
      ABC_Post_Mode    = ABC_Post_Mode,
      ABC_Post_Median  = ABC_Post_Median,
      ABC_CI_lo        = ABC_CI_lo,
      ABC_CI_hi        = ABC_CI_hi,
      ABC_Bias         = ABC_Mode_Bias,
      ABC_Mode_Bias    = ABC_Mode_Bias,
      ABC_Mode_MSE     = ABC_Mode_MSE,
      ABC_Mode_CV      = ABC_Mode_CV,
      ABC_Median_Bias  = ABC_Median_Bias,
      ABC_Median_MSE   = ABC_Median_MSE,
      ABC_Median_CV    = ABC_Median_CV,
      ABC_Cover        = ABC_Cover,
      TMB_Ests         = TMB_Ests,
      TMB_SEs          = TMB_SEs,
      TMB_CI_lo        = TMB_CI_lo,
      TMB_CI_hi        = TMB_CI_hi,
      TMB_Zscore       = TMB_Zscore,
      TMB_Pearson_chat = TMB_Pearson_chat,
      TMB_Bias         = TMB_Bias,
      TMB_MSE          = TMB_MSE,
      TMB_Cover        = TMB_Cover,
      TMB_CV           = TMB_CV,
      Par_abc_i        = Par_abc_i
    )
    
    tryCatch(
      saveRDS(All_results, file = "ABC_All_results_500sims_latest.rds", compress = FALSE),
      error = function(e) NULL
    )
    if (isim %% 10 == 0 || isim == n_sim) {
      safe_save_image(file = "ABC_sim_progress_latest.RData",
                      backup_file = paste0("ABC_sim_progress_backup_", sc_name, "_isim_", isim, ".RData"))
    }
  }
}

# ------------------------------------------------------------------------------
# 5. SUMMARY OUTPUT ACROSS ALL SCENARIOS
# ------------------------------------------------------------------------------
par_names <- c("Abundance", "Survival", "Lambda")
z90_nom <- qnorm(0.95)
summary_rows <- list()

for (sc_name in names(All_results)) {
  res <- All_results[[sc_name]]
  for (ipar in 1:3) {
    z_abs <- abs(res$TMB_Zscore[, ipar])
    implied_vif <- if (any(!is.na(z_abs))) {
      (as.numeric(quantile(z_abs, probs = 0.90, na.rm = TRUE)) / z90_nom)^2
    } else {
      NA_real_
    }
    summary_rows[[length(summary_rows) + 1]] <- data.frame(
      Scenario            = sc_name,
      Parameter           = par_names[ipar],
      ABC_Mode_Med_Bias   = median(res$ABC_Mode_Bias[, ipar], na.rm = TRUE),
      ABC_Median_Med_Bias = median(res$ABC_Median_Bias[, ipar], na.rm = TRUE),
      ABC_Coverage        = mean(res$ABC_Cover[, ipar], na.rm = TRUE),
      ABC_Mode_Med_CV     = median(res$ABC_Mode_CV[, ipar], na.rm = TRUE),
      ABC_Median_Med_CV   = median(res$ABC_Median_CV[, ipar], na.rm = TRUE),
      TMB_Med_Bias        = median(res$TMB_Bias[, ipar], na.rm = TRUE),
      TMB_Coverage        = mean(res$TMB_Cover[, ipar], na.rm = TRUE),
      TMB_Med_CV          = median(res$TMB_CV[, ipar], na.rm = TRUE),
      TMB_Implied_VIF     = implied_vif
    )
  }
}

Summary_table <- do.call(rbind, summary_rows)
print(Summary_table)

tot_time = Sys.time()-st_time
