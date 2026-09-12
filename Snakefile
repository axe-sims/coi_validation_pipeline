# configuration
EMAIL = "your.email@example.com"
MIDORI_NEG_GENES = ["A6", "A8", "CO2", "CO3", "Cytb", "lrRNA", "ND1", "ND2", "ND3", "ND4", "ND4L", "ND5", "ND6", "srRNA"]

MODELS = ["XGBoost", "RF", "GB", "NN"]

rule all:
    input:
        # 1. Compiled Sequence Sets
        "data/intermediate/Positive_Set.fasta.gz", 
        "data/intermediate/Negative_Set.fasta.gz",

        # 2. Feature and Taxonomy Data
        "data/features/Train_Feat.csv.gz",
        "data/features/Test_Feat.csv.gz",
        "data/taxonomy/Train_Taxa.csv.gz",
        "data/taxonomy/Test_Taxa.csv.gz",

        # 3. Data Preparation 
        expand("reports/Stratification_Summary_{split}_{label}.md", 
               split=["Train", "Test"], 
               label=["Positives", "Negatives"]),
        "data/splits/Discarded_Positives.fasta.gz",
        "data/splits/Discarded_Negatives.fasta.gz",

        # 4. EDA 
        "reports/EDA_Report.md",
        
        # 5. Cross-Validation Phase
        "reports/CV_Model_Comparison_Report.md", 
        "reports/Tuned_CV_Model_Comparison_Report.md", 
        
        # 6. Final Model Interpretation Reports
        expand("reports/{model}_Interpretation_Report.md", model=MODELS),
        "reports/Ensemble_Interpretation_Report.md",
        
        # 7. Future Inference Data 
        "results/inference/Discarded_Predictions_Output.csv.gz", 
        "reports/Discarded_Metrics_Report.md",
   
        # 8. Compiled Logs
        "reports/Compiled_Logs.tsv"

# -----------------------------------------------------------------
# DATA GENERATION 
# -----------------------------------------------------------------
rule download_metacoxi:
    output: 
        final="data/raw/MetaCOXI_Positives.fasta.gz",
        meta="data/raw/MetaCOXI_Taxonomy_Metadata.tar.gz",
        summary="reports/data_generation/MetaCOXI_Download_Summary.txt"
    log: time="logs/time/download_metacoxi.txt"
    shell: 
        """
        echo "--- START: $(date) ---" > {log.time}
        /usr/bin/time -v -a -o {log.time} python scripts/download_metacoxi.py -o {output.final} -s {output.summary} -m {output.meta}
        echo "--- END: $(date) ---" >> {log.time}
        """

rule download_midori_positives:
    output: 
        final="data/raw/Midori_COI_Positives.fasta.gz",        
        summary="reports/data_generation/Midori_COI_Download_Summary.txt"
    log: time="logs/time/download_midori_positives.txt"
    shell: 
        """
        echo "--- START: $(date) ---" > {log.time}
        /usr/bin/time -v -a -o {log.time} python scripts/download_coi_midori2.py -o {output.final} -s {output.summary}
        echo "--- END: $(date) ---" >> {log.time}
        """  

rule download_midori_negatives:
    output: 
        final="data/raw/Midori_NonCOI_Negatives.fasta.gz",
        summary="reports/data_generation/Midori_NonCOI_Download_Summary.txt"
    log: time="logs/time/download_midori_negatives.txt"
    shell: 
        """
        echo "--- START: $(date) ---" > {log.time}
        /usr/bin/time -v -a -o {log.time} python scripts/download_non_coi_midori2.py -o {output.final} -s {output.summary}
        echo "--- END: $(date) ---" >> {log.time}
        """

rule download_refseq_nuclear:
    output: 
        fasta="data/raw/Non_Mit_Negatives.fasta.gz",
        report="reports/data_generation/RefSeq_QC_Report.txt"
    log: time="logs/time/download_refseq_nuclear.txt"
    shell: 
        """
        echo "--- START: $(date) ---" > {log.time}
        /usr/bin/time -v -a -o {log.time} python scripts/download_non_mit_ncbi.py -o {output.fasta} -e {EMAIL} -t 1500000 -r {output.report}
        echo "--- END: $(date) ---" >> {log.time}
        """

rule merge_positives:
    input: 
        midori="data/raw/Midori_COI_Positives.fasta.gz",
        meta="data/raw/MetaCOXI_Positives.fasta.gz"
    output: "data/intermediate/Positive_Set.fasta.gz"
    log: time="logs/time/merge_positives.txt"
    shell: 
        """
        echo "--- START: $(date) ---" > {log.time}
        /usr/bin/time -v -a -o {log.time} python scripts/merge_fasta.py -i {input.midori} {input.meta} -o {output}
        echo "--- END: $(date) ---" >> {log.time}
        """

rule split_positives:
    input: "data/intermediate/Positive_Set.fasta.gz"
    output:
        train="data/splits/Train_Positives.fasta.gz",
        test="data/splits/Test_Positives.fasta.gz"
    log: time="logs/time/split_positives.txt"
    shell: 
        """
        echo "--- START: $(date) ---" > {log.time}
        /usr/bin/time -v -a -o {log.time} python scripts/train_test_split.py -i {input} -tr {output.train} -te {output.test} -s 0.1
        echo "--- END: $(date) ---" >> {log.time}
        """

# -----------------------------------------------------------------
# SYNTHETIC DATA GENERATION
# -----------------------------------------------------------------

rule find_orfs:
    input: "data/splits/Train_Positives.fasta.gz"
    output: "data/intermediate/Train_Positives_wORF.tsv.gz"
    log: time="logs/time/find_orfs.txt"
    shell: 
        """
        echo "--- START: $(date) ---" > {log.time}
        /usr/bin/time -v -a -o {log.time} python scripts/calculate_orfs.py -i {input} -o {output}
        echo "--- END: $(date) ---" >> {log.time}
        """

rule generate_numts:
    input: "data/intermediate/Train_Positives_wORF.tsv.gz"
    output: "data/intermediate/NUMTs_Negatives.fasta.gz"
    log: time="logs/time/generate_numts.txt"
    shell: 
        """
        echo "--- START: $(date) ---" > {log.time}
        /usr/bin/time -v -a -o {log.time} python scripts/generate_numts.py -i {input} -o {output}
        echo "--- END: $(date) ---" >> {log.time}
        """ 

rule merge_negatives:
    input: 
        numts="data/intermediate/NUMTs_Negatives.fasta.gz",
        non_mit="data/raw/Non_Mit_Negatives.fasta.gz",
        non_coi="data/raw/Midori_NonCOI_Negatives.fasta.gz"
    output: "data/intermediate/Negative_Set.fasta.gz"
    log: time="logs/time/merge_negatives.txt"
    shell: 
        """
        echo "--- START: $(date) ---" > {log.time}
        /usr/bin/time -v -a -o {log.time} python scripts/merge_fasta.py -i {input.numts} {input.non_mit} {input.non_coi} -o {output}
        echo "--- END: $(date) ---" >> {log.time}
        """

rule split_negatives:
    input: "data/intermediate/Negative_Set.fasta.gz"
    output:
        train="data/splits/Train_Negatives.fasta.gz",
        test="data/splits/Test_Negatives.fasta.gz"
    log: time="logs/time/split_negatives.txt"
    shell: 
        """
        echo "--- START: $(date) ---" > {log.time}
        /usr/bin/time -v -a -o {log.time} python scripts/train_test_split.py -i {input} -tr {output.train} -te {output.test} -s 0.1
        echo "--- END: $(date) ---" >> {log.time}
        """

rule generate_taxonomy_index:
    input:
        fasta = "data/splits/{split}_{label}.fasta.gz",
        meta = "data/raw/MetaCOXI_Taxonomy_Metadata.tar.gz"
    output:
        taxa = "data/taxonomy/{split}_{label}_Taxa.csv.gz"
    log: time="logs/time/generate_taxonomy_index_{split}_{label}.txt"
    shell:
        """
        echo "--- START: $(date) ---" > {log.time}
        /usr/bin/time -v -a -o {log.time} python scripts/get_taxonomy.py \
            -i {input.fasta} \
            -o {output.taxa} \
            -m {input.meta}
        echo "--- END: $(date) ---" >> {log.time}
        """

rule balance_stratified:
    input: 
        fasta="data/splits/{split}_{label}.fasta.gz",
        taxa="data/taxonomy/{split}_{label}_Taxa.csv.gz" 
    output: 
        balanced="data/splits/Stratified_{split}_{label}.fasta.gz",
        report="reports/Stratification_Summary_{split}_{label}.md",
        discard="data/intermediate/Discarded_{split}_{label}.fasta.gz"
    params:
        target=lambda wildcards: 1000 if wildcards.split.lower() == "train" else 100,
        rank="Class"
    log: time="logs/time/balance_stratified_{split}_{label}.txt"
    shell: 
        """
        echo "--- START: $(date) ---" > {log.time}
        /usr/bin/time -v -a -o {log.time} python scripts/balance_lengths.py \
            --input {input.fasta} \
            --output {output.balanced} \
            --out_discarded {output.discard} \
            --taxa_csv {input.taxa} \
            --group_by_rank {params.rank} \
            --target_per_bin {params.target} \
            --summary_report {output.report}
        echo "--- END: $(date) ---" >> {log.time}
        """

rule merge_discarded:
    input:
        train_discard="data/intermediate/Discarded_Train_{label}.fasta.gz",
        test_discard="data/intermediate/Discarded_Test_{label}.fasta.gz"  
    output:
        "data/splits/Discarded_{label}.fasta.gz" 
    log: time="logs/time/merge_discarded_{label}.txt"
    shell:
        """
        echo "--- START: $(date) ---" > {log.time}
        /usr/bin/time -v -a -o {log.time} python scripts/merge_fasta.py -i {input.train_discard} {input.test_discard} -o {output}
        echo "--- END: $(date) ---" >> {log.time}
        """

rule augment_and_merge:
    input: 
        source="data/splits/{split}_{label}.fasta.gz", 
        existing="data/splits/Stratified_{split}_{label}.fasta.gz"
    output: 
        "data/splits/Augmented_{split}_{label}.fasta.gz"
    params:
        target=lambda wildcards: 16000 if wildcards.split.lower() == "train" else 1600
    log: time="logs/time/augment_and_merge_{split}_{label}.txt"
    shell: 
        """
        echo "--- START: $(date) ---" > {log.time}
        /usr/bin/time -v -a -o {log.time} python scripts/augment_merge.py \
            --input {input.source} \
            --existing {input.existing} \
            --output {output} \
            --target_count {params.target}
        echo "--- END: $(date) ---" >> {log.time}
        """

rule final_class_balance:
    input:
        pos="data/splits/Augmented_{split}_Positives.fasta.gz",
        neg="data/splits/Augmented_{split}_Negatives.fasta.gz"
    output:
        pos="data/splits/Balanced_{split}_Positives.fasta.gz",
        neg="data/splits/Balanced_{split}_Negatives.fasta.gz"
    log: time="logs/time/final_class_balance_{split}.txt"
    shell:
        """
        echo "--- START: $(date) ---" > {log.time}
        /usr/bin/time -v -a -o {log.time} python scripts/match_class_balance.py \
            --fasta1 {input.pos} \
            --fasta2 {input.neg} \
            --out1 {output.pos} \
            --out2 {output.neg}
        echo "--- END: $(date) ---" >> {log.time}
        """

rule extract_train_features:
    input:
        train_pos="data/splits/Balanced_Train_Positives.fasta.gz",
        test_pos="data/splits/Balanced_Test_Positives.fasta.gz",
        train_neg="data/splits/Balanced_Train_Negatives.fasta.gz",
        test_neg="data/splits/Balanced_Test_Negatives.fasta.gz",
        dict_train_pos="data/taxonomy/Train_Positives_Taxa.csv.gz",
        dict_test_pos="data/taxonomy/Test_Positives_Taxa.csv.gz",
        dict_train_neg="data/taxonomy/Train_Negatives_Taxa.csv.gz",
        dict_test_neg="data/taxonomy/Test_Negatives_Taxa.csv.gz"
    output: 
        train_pos_feat="data/features/Feat_Train_Pos.csv.gz",
        train_pos_taxa="data/taxonomy/Taxa_Train_Pos.csv.gz",
        test_pos_feat="data/features/Feat_Test_Pos.csv.gz",
        test_pos_taxa="data/taxonomy/Taxa_Test_Pos.csv.gz",
        train_neg_feat="data/features/Feat_Train_Neg.csv.gz",
        train_neg_taxa="data/taxonomy/Taxa_Train_Neg.csv.gz",
        test_neg_feat="data/features/Feat_Test_Neg.csv.gz",
        test_neg_taxa="data/taxonomy/Taxa_Test_Neg.csv.gz"
    log: time="logs/time/extract_train_features.txt"
    shell:
        """
        echo "--- START: $(date) ---" > {log.time}
        /usr/bin/time -v -a -o {log.time} python scripts/extract_features.py -i {input.train_pos} -t {input.dict_train_pos} --out_features {output.train_pos_feat} --out_taxonomy {output.train_pos_taxa} -l 1
        /usr/bin/time -v -a -o {log.time} python scripts/extract_features.py -i {input.test_pos} -t {input.dict_test_pos} --out_features {output.test_pos_feat} --out_taxonomy {output.test_pos_taxa} -l 1
        
        /usr/bin/time -v -a -o {log.time} python scripts/extract_features.py -i {input.train_neg} -t {input.dict_train_neg} --out_features {output.train_neg_feat} --out_taxonomy {output.train_neg_taxa} -l 0
        /usr/bin/time -v -a -o {log.time} python scripts/extract_features.py -i {input.test_neg} -t {input.dict_test_neg} --out_features {output.test_neg_feat} --out_taxonomy {output.test_neg_taxa} -l 0
        echo "--- END: $(date) ---" >> {log.time}
        """

rule merge_train_test_sets:
    input:
        train_pos_feat="data/features/Feat_Train_Pos.csv.gz",
        train_neg_feat="data/features/Feat_Train_Neg.csv.gz",
        test_pos_feat="data/features/Feat_Test_Pos.csv.gz",
        test_neg_feat="data/features/Feat_Test_Neg.csv.gz",
        train_pos_taxa="data/taxonomy/Taxa_Train_Pos.csv.gz",
        train_neg_taxa="data/taxonomy/Taxa_Train_Neg.csv.gz",
        test_pos_taxa="data/taxonomy/Taxa_Test_Pos.csv.gz",
        test_neg_taxa="data/taxonomy/Taxa_Test_Neg.csv.gz"
    output:
        train_feat="data/features/Train_Feat.csv.gz",
        test_feat="data/features/Test_Feat.csv.gz",
        train_taxa="data/taxonomy/Train_Taxa.csv.gz",
        test_taxa="data/taxonomy/Test_Taxa.csv.gz"
    log: time="logs/time/merge_train_test_sets.txt"
    shell:
        """
        echo "--- START: $(date) ---" > {log.time}
        # merging feature data
        /usr/bin/time -v -a -o {log.time} python scripts/merge_csv.py --pos {input.train_pos_feat} --neg {input.train_neg_feat} --out {output.train_feat}
        /usr/bin/time -v -a -o {log.time} python scripts/merge_csv.py --pos {input.test_pos_feat} --neg {input.test_neg_feat} --out {output.test_feat}

        # merging taxonomy data
        /usr/bin/time -v -a -o {log.time} python scripts/merge_csv.py --pos {input.train_pos_taxa} --neg {input.train_neg_taxa} --out {output.train_taxa}
        /usr/bin/time -v -a -o {log.time} python scripts/merge_csv.py --pos {input.test_pos_taxa} --neg {input.test_neg_taxa} --out {output.test_taxa}
        echo "--- END: $(date) ---" >> {log.time}
        """

# -----------------------------------------------------------------
# EDA AND PREPROCESSING
# -----------------------------------------------------------------

rule run_eda_and_preprocessing:
    input:
        train_feat="data/features/Train_Feat.csv.gz", 
        test_feat="data/features/Test_Feat.csv.gz",
        train_taxa="data/taxonomy/Train_Taxa.csv.gz",
        test_taxa="data/taxonomy/Test_Taxa.csv.gz"
    output:
        train_features="data/features/Train_Feat_Cleaned.csv.gz",
        test_features="data/features/Test_Feat_Cleaned.csv.gz",
        report="reports/EDA_Report.md",
        plot_class="results/eda/Class_Distribution.png",
        plot_feat="results/eda/Feature_Distribution.png",
        plot_kmers="results/eda/Kmer_Distribution.png",
        plot_taxa="results/eda/Taxa_Distribution.png",
        plot_corr="results/eda/Correlation_Heatmap.png" 
    log: time="logs/time/run_eda_and_preprocessing.txt"
    shell:
        """
        echo "--- START: $(date) ---" > {log.time}
        /usr/bin/time -v -a -o {log.time} python scripts/eda_analysis.py \
            --train_in {input.train_feat} \
            --test_in {input.test_feat} \
            --train_meta_in {input.train_taxa} \
            --test_meta_in {input.test_taxa} \
            --train_out {output.train_features} \
            --test_out {output.test_features} \
            --report_out {output.report} \
            --plot_class {output.plot_class} \
            --plot_feat {output.plot_feat} \
            --plot_kmers {output.plot_kmers} \
            --plot_taxa {output.plot_taxa} \
            --plot_corr {output.plot_corr} 
        echo "--- END: $(date) ---" >> {log.time}
        """

rule generate_cv_folds:
    input:
        cleaned_data="data/features/Train_Feat_Cleaned.csv.gz" 
    output:
        fold_dir=directory("results/cv_folds")
    params:
        k_folds=10
    log: time="logs/time/generate_cv_folds.txt"
    shell:
        """
        echo "--- START: $(date) ---" > {log.time}
        /usr/bin/time -v -a -o {log.time} python scripts/create_cv_folds.py \
            --input {input.cleaned_data} \
            --outdir {output.fold_dir} \
            --folds {params.k_folds}
        echo "--- END: $(date) ---" >> {log.time}
        """

# -----------------------------------------------------------------
# CROSS-VALIDATION AND MODEL SELECTION
# -----------------------------------------------------------------
rule compare_models_cv:
    input:
        folds_dir="results/cv_folds",
        train_feat="data/features/Train_Feat_Cleaned.csv.gz",
        test_feat="data/features/Test_Feat_Cleaned.csv.gz" 
    output:
        report="reports/CV_Model_Comparison_Report.md"
    log: time="logs/time/compare_models_cv.txt"
    shell:
        """
        echo "--- START: $(date) ---" > {log.time}
        /usr/bin/time -v -a -o {log.time} python scripts/model_selection_cv.py \
        --folds_dir {input.folds_dir} \
        --train_feat {input.train_feat} \
        --test_feat {input.test_feat} \
        --report_out {output.report}
        echo "--- END: $(date) ---" >> {log.time}
        """

rule tuned_models_cv:
    input:
        folds_dir="results/cv_folds",
        full_train="data/features/Train_Feat_Cleaned.csv.gz", 
        holdout_test="data/features/Test_Feat_Cleaned.csv.gz",
        rf_json="models/best_rf_params.json",
        gb_json="models/best_gb_params.json",
        xgb_json="models/best_xgb_params.json",
        nn_json="models/best_nn_params.json"
    output:
        report="reports/Tuned_CV_Model_Comparison_Report.md",
        roc_plot="results/evaluation/Tuned_CV_Model_Comparison_ROC.png"  
    params:
        folds_dir="results/cv_folds"
    log: time="logs/time/tuned_models_cv.txt"
    shell:
        """
        echo "--- START: $(date) ---" > {log.time}
        /usr/bin/time -v -a -o {log.time} python -u scripts/tuned_cv.py \
            --folds_dir {params.folds_dir} \
            --full_train {input.full_train} \
            --holdout_test {input.holdout_test} \
            --rf_params {input.rf_json} \
            --gb_params {input.gb_json} \
            --xgb_params {input.xgb_json} \
            --nn_params {input.nn_json} \
            --report_out {output.report} \
            --plot_out {output.roc_plot}
        echo "--- END: $(date) ---" >> {log.time}
        """
# -----------------------------------------------------------------
# MODEL TRAINING & EVALUATION
# -----------------------------------------------------------------

rule train_xgb:
    input:
        train_features="data/features/Train_Feat_Cleaned.csv.gz",
        test_features="data/features/Test_Feat_Cleaned.csv.gz"
    output:
        model_pkl="models/Best_XGBoost_Model.pkl",
        predictions="results/evaluation/XGBoost_Test_Set_Predictions_wProb.csv.gz",
        cols_pkl="models/XGBoost_expected_cols.pkl",
        scaler_pkl="models/XGBoost_deployment_scaler.pkl",
        test_scaled="data/inference/XGBoost_Test_Scaled.csv.gz",
        params_json="models/best_xgb_params.json"
    log: time="logs/time/train_xgb.txt"
    shell:
        """
        echo "--- START: $(date) ---" > {log.time}
        /usr/bin/time -v -a -o {log.time} python scripts/final_model_training.py \
            --train_in {input.train_features} \
            --test_in {input.test_features} \
            --out_model {output.model_pkl} \
            --out_preds {output.predictions} \
            --out_test_scaled {output.test_scaled} \
            --out_params {output.params_json} \
            --model_type XGBoost
        echo "--- END: $(date) ---" >> {log.time}
        """

rule train_rf:
    input:
        train_features="data/features/Train_Feat_Cleaned.csv.gz",
        test_features="data/features/Test_Feat_Cleaned.csv.gz"
    output:
        model_pkl="models/Best_RF_Model.pkl",
        predictions="results/evaluation/RF_Test_Set_Predictions_wProb.csv.gz",
        cols_pkl="models/RF_expected_cols.pkl",
        scaler_pkl="models/RF_deployment_scaler.pkl",
        test_scaled="data/inference/RF_Test_Scaled.csv.gz",
        params_json="models/best_rf_params.json"
    log: time="logs/time/train_rf.txt"
    shell:
        """
        echo "--- START: $(date) ---" > {log.time}
        /usr/bin/time -v -a -o {log.time} python scripts/final_model_training.py \
            --train_in {input.train_features} \
            --test_in {input.test_features} \
            --out_model {output.model_pkl} \
            --out_preds {output.predictions} \
            --out_test_scaled {output.test_scaled} \
            --out_params {output.params_json} \
            --model_type RF
        echo "--- END: $(date) ---" >> {log.time}
        """

rule train_gb:
    input:
        train_features="data/features/Train_Feat_Cleaned.csv.gz",
        test_features="data/features/Test_Feat_Cleaned.csv.gz"
    output:
        model_pkl="models/Best_GB_Model.pkl",
        predictions="results/evaluation/GB_Test_Set_Predictions_wProb.csv.gz",
        cols_pkl="models/GB_expected_cols.pkl",
        scaler_pkl="models/GB_deployment_scaler.pkl",
        test_scaled="data/inference/GB_Test_Scaled.csv.gz",
        params_json="models/best_gb_params.json"
    log: time="logs/time/train_gb.txt"
    shell:
        """
        echo "--- START: $(date) ---" > {log.time}
        /usr/bin/time -v -a -o {log.time} python scripts/final_model_training.py \
            --train_in {input.train_features} \
            --test_in {input.test_features} \
            --out_model {output.model_pkl} \
            --out_preds {output.predictions} \
            --out_test_scaled {output.test_scaled} \
            --out_params {output.params_json} \
            --model_type GB
        echo "--- END: $(date) ---" >> {log.time}
        """

rule train_nn:
    input:
        train_features="data/features/Train_Feat_Cleaned.csv.gz",
        test_features="data/features/Test_Feat_Cleaned.csv.gz"
    output:
        model_pkl="models/Best_NN_Model.pkl",
        predictions="results/evaluation/NN_Test_Set_Predictions_wProb.csv.gz",
        cols_pkl="models/NN_expected_cols.pkl",
        scaler_pkl="models/NN_deployment_scaler.pkl",
        test_scaled="data/inference/NN_Test_Scaled.csv.gz",
        params_json="models/best_nn_params.json"
    log: time="logs/time/train_nn.txt"
    shell:
        """
        echo "--- START: $(date) ---" > {log.time}
        /usr/bin/time -v -a -o {log.time} python scripts/final_model_training.py \
            --train_in {input.train_features} \
            --test_in {input.test_features} \
            --out_model {output.model_pkl} \
            --out_preds {output.predictions} \
            --out_test_scaled {output.test_scaled} \
            --out_params {output.params_json} \
            --model_type NN
        echo "--- END: $(date) ---" >> {log.time}
        """

rule train_ensemble:
    input:
        train_data="data/features/Train_Feat_Cleaned.csv.gz",
        test_data="data/features/Test_Feat_Cleaned.csv.gz"
    output:
        model_pkl="models/Ensemble_Stacking_Model.pkl",
        predictions="results/evaluation/Ensemble_Test_Set_Predictions_wProb.csv.gz",
        cols_pkl="models/Ensemble_expected_cols.pkl",
        scaler_pkl="models/Ensemble_deployment_scaler.pkl",
        test_scaled="data/inference/Ensemble_Test_Scaled.csv.gz"
    threads: 30
    log: time="logs/time/train_ensemble.txt"
    shell:
        """
        echo "--- START: $(date) ---" > {log.time}
        /usr/bin/time -v -a -o {log.time} python scripts/ensemble_model.py \
            --train_data {input.train_data} \
            --test_data {input.test_data} \
            --out_cols {output.cols_pkl} \
            --out_scaler {output.scaler_pkl} \
            --out_test_scaled {output.test_scaled} \
            --out_model {output.model_pkl} \
            --out_preds {output.predictions}
        echo "--- END: $(date) ---" >> {log.time}
        """

rule evaluate_xgb:
    input:
        model="models/Best_XGBoost_Model.pkl",
        test_data="data/inference/XGBoost_Test_Scaled.csv.gz",
        preds="results/evaluation/XGBoost_Test_Set_Predictions_wProb.csv.gz",
        params_json="models/best_xgb_params.json",
        test_taxa="data/taxonomy/Test_Taxa.csv.gz"  
    output:
        out_csv="results/evaluation/XGBoost_Feature_Importance.csv.gz",
        out_gain="results/evaluation/XGBoost_Plot_Gain.png",
        out_weight="results/evaluation/XGBoost_Plot_Weight.png",
        out_cm="results/evaluation/XGBoost_Plot_CM.png",
        out_roc="results/evaluation/XGBoost_Plot_ROC.png",
        out_density="results/evaluation/XGBoost_Plot_Density.png",
        out_cutoff="results/evaluation/XGBoost_Plot_Cutoff_Tuning.png",
        out_errors="results/evaluation/XGBoost_Plot_Errors.png",
        out_taxa_errors="results/evaluation/XGBoost_Plot_Taxa_Errors.png",
        out_md="reports/XGBoost_Interpretation_Report.md",
        borderline_csv="results/evaluation/XGBoost_Borderline_Sequences.csv",
        borderline_feat_plot="results/evaluation/XGBoost_Plot_Borderline_Features.png"
    log: time="logs/time/evaluate_xgb.txt"
    shell:
        """
        echo "--- START: $(date) ---" > {log.time}
        /usr/bin/time -v -a -o {log.time} python scripts/xgb_model_evaluation_report.py \
            --model {input.model} \
            --test_data {input.test_data} \
            --preds {input.preds} \
            --test_taxa {input.test_taxa} \
            --params_json {input.params_json} \
            --out_csv {output.out_csv} \
            --out_gain {output.out_gain} \
            --out_weight {output.out_weight} \
            --out_cm {output.out_cm} \
            --out_roc {output.out_roc} \
            --out_density {output.out_density} \
            --out_cutoff {output.out_cutoff} \
            --out_errors {output.out_errors} \
            --out_taxa_errors {output.out_taxa_errors} \
            --out_md {output.out_md} \
            --out_borderline_csv {output.borderline_csv} \
            --out_borderline_features {output.borderline_feat_plot}
        echo "--- END: $(date) ---" >> {log.time}
        """

rule evaluate_rf:
    input:
        model="models/Best_RF_Model.pkl",
        test_data="data/inference/RF_Test_Scaled.csv.gz",  
        preds="results/evaluation/RF_Test_Set_Predictions_wProb.csv.gz",
        params_json="models/best_rf_params.json",
        test_taxa="data/taxonomy/Test_Taxa.csv.gz" 
    output:
        report="reports/RF_Interpretation_Report.md",
        importance_csv="results/evaluation/RF_Feature_Importance.csv.gz",
        plot_imp="results/evaluation/RF_Plot_Standard_Imp.png",
        plot_shap="results/evaluation/RF_Plot_SHAP.png",
        plot_pdp="results/evaluation/RF_Plot_PDP.png",
        plot_cm="results/evaluation/RF_Plot_CM.png",
        plot_roc="results/evaluation/RF_Plot_ROC.png",
        plot_density="results/evaluation/RF_Plot_Density.png",
        plot_cutoff="results/evaluation/RF_Plot_Cutoff_Tuning.png", 
        plot_errors="results/evaluation/RF_Plot_Errors.png",
        plot_taxa_errors="results/evaluation/RF_Plot_Taxa_Errors.png",
        borderline_csv="results/evaluation/RF_Borderline_Sequences.csv",
        borderline_feat_plot="results/evaluation/RF_Plot_Borderline_Features.png"
    log: time="logs/time/evaluate_rf.txt"
    shell:
        """
        echo "--- START: $(date) ---" > {log.time}
        /usr/bin/time -v -a -o {log.time} python scripts/rf_model_evaluation_report.py \
            --model {input.model} \
            --test_data {input.test_data} \
            --preds {input.preds} \
            --test_taxa {input.test_taxa} \
            --params_json {input.params_json} \
            --out_csv {output.importance_csv} \
            --out_imp_plot {output.plot_imp} \
            --out_shap {output.plot_shap} \
            --out_pdp {output.plot_pdp} \
            --out_cm {output.plot_cm} \
            --out_roc {output.plot_roc} \
            --out_density {output.plot_density} \
            --out_cutoff {output.plot_cutoff} \
            --out_errors {output.plot_errors} \
            --out_taxa_errors {output.plot_taxa_errors} \
            --out_md {output.report} \
            --out_borderline_csv {output.borderline_csv} \
            --out_borderline_features {output.borderline_feat_plot}
        echo "--- END: $(date) ---" >> {log.time}
        """

rule evaluate_gb:
    input:
        model_pkl="models/Best_GB_Model.pkl",
        test_scaled="data/inference/GB_Test_Scaled.csv.gz",  
        predictions="results/evaluation/GB_Test_Set_Predictions_wProb.csv.gz",
        params_json="models/best_gb_params.json",
        test_taxa="data/taxonomy/Test_Taxa.csv.gz" 
    output:
        out_csv="results/evaluation/GB_Feature_Importance_Scores.csv.gz",
        out_top20="results/evaluation/GB_Plot_Top20_Importance.png",
        out_cm="results/evaluation/GB_Plot_CM.png",
        out_roc="results/evaluation/GB_Plot_ROC.png",
        out_density="results/evaluation/GB_Plot_Density.png",
        out_cutoff="results/evaluation/GB_Plot_Cutoff_Tuning.png", 
        out_errors="results/evaluation/GB_Plot_Errors.png",
        out_taxa_errors="results/evaluation/GB_Plot_Taxa_Errors.png",
        out_md="reports/GB_Interpretation_Report.md",
        borderline_csv="results/evaluation/GB_Borderline_Sequences.csv.gz",
        borderline_feat_plot="results/evaluation/GB_Plot_Borderline_Features.png"
    log: time="logs/time/evaluate_gb.txt"
    shell:
        """
        echo "--- START: $(date) ---" > {log.time}
        /usr/bin/time -v -a -o {log.time} python scripts/gb_model_evaluation_report.py \
            --model {input.model_pkl} \
            --test_data {input.test_scaled} \
            --preds {input.predictions} \
            --test_taxa {input.test_taxa} \
            --params_json {input.params_json} \
            --out_csv {output.out_csv} \
            --out_top20 {output.out_top20} \
            --out_cm {output.out_cm} \
            --out_roc {output.out_roc} \
            --out_density {output.out_density} \
            --out_cutoff {output.out_cutoff} \
            --out_errors {output.out_errors} \
            --out_taxa_errors {output.out_taxa_errors} \
            --out_md {output.out_md} \
            --out_borderline_csv {output.borderline_csv} \
            --out_borderline_features {output.borderline_feat_plot}
        echo "--- END: $(date) ---" >> {log.time}
        """

rule evaluate_nn:
    input:
        model="models/Best_NN_Model.pkl",
        test_data="data/inference/NN_Test_Scaled.csv.gz",
        preds="results/evaluation/NN_Test_Set_Predictions_wProb.csv.gz",
        params_json="models/best_nn_params.json",
        test_taxa="data/taxonomy/Test_Taxa.csv.gz"  
    output:
        out_csv="results/evaluation/NN_Feature_Importance.csv.gz",
        out_gain="results/evaluation/NN_Plot_Imp_Top20.png",
        out_cm="results/evaluation/NN_Plot_CM.png",
        out_roc="results/evaluation/NN_Plot_ROC.png",
        out_density="results/evaluation/NN_Plot_Density.png",
        out_cutoff="results/evaluation/NN_Plot_Cutoff_Tuning.png",
        out_errors="results/evaluation/NN_Plot_Errors.png",
        out_taxa_errors="results/evaluation/NN_Plot_Taxa_Errors.png",
        out_md="reports/NN_Interpretation_Report.md",
        borderline_csv="results/evaluation/NN_Borderline_Sequences.csv",
        borderline_feat_plot="results/evaluation/NN_Plot_Borderline_Features.png"
    log: time="logs/time/evaluate_nn.txt"
    shell:
        """
        echo "--- START: $(date) ---" > {log.time}
        /usr/bin/time -v -a -o {log.time} python scripts/nn_model_evaluation_report.py \
            --model {input.model} \
            --test_data {input.test_data} \
            --preds {input.preds} \
            --test_taxa {input.test_taxa} \
            --params_json {input.params_json} \
            --out_csv {output.out_csv} \
            --out_gain {output.out_gain} \
            --out_cm {output.out_cm} \
            --out_roc {output.out_roc} \
            --out_density {output.out_density} \
            --out_cutoff {output.out_cutoff} \
            --out_errors {output.out_errors} \
            --out_taxa_errors {output.out_taxa_errors} \
            --out_md {output.out_md} \
            --out_borderline_csv {output.borderline_csv} \
            --out_borderline_features {output.borderline_feat_plot}
        echo "--- END: $(date) ---" >> {log.time}
        """

rule evaluate_ensemble:
    input:
        preds="results/evaluation/Ensemble_Test_Set_Predictions_wProb.csv.gz",
        test_taxa="data/taxonomy/Test_Taxa.csv.gz"
    output:
        report="reports/Ensemble_Interpretation_Report.md",
        plot_cm="results/evaluation/Ensemble_Plot_CM.png",
        plot_roc="results/evaluation/Ensemble_Plot_ROC.png",
        plot_density="results/evaluation/Ensemble_Plot_Density.png",
        plot_cutoff="results/evaluation/Ensemble_Plot_Cutoff_Tuning.png",
        plot_errors="results/evaluation/Ensemble_Plot_Errors.png",
        plot_taxa_errors="results/evaluation/Ensemble_Plot_Taxa_Errors.png"
    log: time="logs/time/evaluate_ensemble.txt"
    shell:
        """
        echo "--- START: $(date) ---" > {log.time}
        /usr/bin/time -v -a -o {log.time} python scripts/ensemble_evaluation_report.py \
            --preds {input.preds} \
            --test_taxa {input.test_taxa} \
            --out_cm {output.plot_cm} \
            --out_roc {output.plot_roc} \
            --out_density {output.plot_density} \
            --out_cutoff {output.plot_cutoff} \
            --out_errors {output.plot_errors} \
            --out_taxa_errors {output.plot_taxa_errors} \
            --out_md {output.report}
        echo "--- END: $(date) ---" >> {log.time}
        """

# -----------------------------------------------------------------
# INFERENCE ON NEW LABELED DATA
# -----------------------------------------------------------------

rule extract_features_remainders:
    input:
        pos="data/splits/Discarded_Positives.fasta.gz",
        neg="data/splits/Discarded_Negatives.fasta.gz",
        pos_dict="data/taxonomy/Discarded_Positives_Taxa.csv.gz", 
        neg_dict="data/taxonomy/Discarded_Negatives_Taxa.csv.gz"  
    output:
        pos_feat="data/features/Discarded_Positives_Features.csv.gz",
        pos_taxa="data/features/Discarded_Positives_Taxa.csv.gz",
        neg_feat="data/features/Discarded_Negatives_Features.csv.gz",
        neg_taxa="data/features/Discarded_Negatives_Taxa.csv.gz"
    log: time="logs/time/extract_features_remainders.txt"
    shell:
        """
        echo "--- START: $(date) ---" > {log.time}
        /usr/bin/time -v -a -o {log.time} python scripts/extract_features.py \
            -i {input.pos} \
            --out_features {output.pos_feat} \
            --out_taxonomy {output.pos_taxa} \
            -t {input.pos_dict} \
            -l 1
            
        /usr/bin/time -v -a -o {log.time} python scripts/extract_features.py \
            -i {input.neg} \
            --out_features {output.neg_feat} \
            --out_taxonomy {output.neg_taxa} \
            -t {input.neg_dict} \
            -l 0
        echo "--- END: $(date) ---" >> {log.time}
        """

rule merge_remainder_features:
    input:
        pos_feat="data/features/Discarded_Positives_Features.csv.gz",
        neg_feat="data/features/Discarded_Negatives_Features.csv.gz"
    output:
        merged_feat="data/features/Discarded_Features.csv.gz"
    log: time="logs/time/merge_remainder_features.txt"
    shell:
        """
        echo "--- START: $(date) ---" > {log.time}
        /usr/bin/time -v -a -o {log.time} bash -c 'zcat {input.pos_feat} | gzip > {output.merged_feat}'      
        /usr/bin/time -v -a -o {log.time} bash -c 'zcat {input.neg_feat} | tail -n +2 | gzip >> {output.merged_feat}'
        echo "--- END: $(date) ---" >> {log.time}
        """

rule predict_new_labeled_data:
    input:
        new_data="data/features/Discarded_Features.csv.gz",
        scaler="models/NN_deployment_scaler.pkl",
        cols="models/NN_expected_cols.pkl",
        model="models/Best_NN_Model.pkl"
    output:
        predictions="results/inference/Discarded_Predictions_Output.csv.gz"
    log: time="logs/time/predict_new_labeled_data.txt"
    shell:
        """
        echo "--- START: $(date) ---" > {log.time}
        /usr/bin/time -v -a -o {log.time} python scripts/predict_new_data.py \
            --new_data {input.new_data} \
            --scaler {input.scaler} \
            --cols {input.cols} \
            --model {input.model} \
            --output {output.predictions}
        echo "--- END: $(date) ---" >> {log.time}
        """

rule generate_new_labeled_report:
    input: predictions="results/inference/Discarded_Predictions_Output.csv.gz"
    output: report="reports/Discarded_Metrics_Report.md"
    log: time="logs/time/generate_new_labeled_report.txt"
    shell: 
        """
        echo "--- START: $(date) ---" > {log.time}
        /usr/bin/time -v -a -o {log.time} python scripts/generate_prediction_report.py --predictions_csv {input.predictions} --report_out {output.report}
        echo "--- END: $(date) ---" >> {log.time}
        """

# -----------------------------------------------------------------
# LOG COMPILATION
# -----------------------------------------------------------------

rule compile_all_logs:
    input:
        "results/evaluation/Ensemble_Taxonomic_Bias_Plot.png",
        "results/inference/Discarded_Predictions_Output.csv.gz"
    output:
        "reports/Compiled_Logs.tsv"
    shell:
        """
        python scripts/compile_logs.py --log_dir logs/time --output {output}
        """
