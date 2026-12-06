### Results on the validation set (mean over seeds; fp and fn are mean error counts)

| split | feature_set | model | f1 | f1_std | fpr | recall_at_fpr_0_1pct | fp | fn | n_eval |
|---|---|---|---|---|---|---|---|---|---|
| domain_grouped | all | logreg | 0.9999 | 0.0000 | 0.00000 | 1.0000 | 0.0 | 3.3 | 35555 |
| domain_grouped | all | random_forest | 1.0000 | 0.0000 | 0.00000 | 1.0000 | 0.0 | 1.3 | 35555 |
| domain_grouped | all | xgboost | 0.9999 | 0.0000 | 0.00000 | 1.0000 | 0.0 | 1.7 | 35555 |
| domain_grouped | no_similarity_index | logreg | 0.9992 | 0.0002 | 0.00049 | 0.9994 | 10.0 | 14.7 | 35555 |
| domain_grouped | no_similarity_index | random_forest | 0.9999 | 0.0001 | 0.00002 | 1.0000 | 0.3 | 4.0 | 35555 |
| domain_grouped | no_similarity_index | xgboost | 1.0000 | 0.0000 | 0.00002 | 1.0000 | 0.3 | 0.7 | 35555 |
| domain_grouped | no_derived | logreg | 0.9992 | 0.0002 | 0.00044 | 0.9994 | 9.0 | 16.3 | 35555 |
| domain_grouped | no_derived | random_forest | 0.9999 | 0.0001 | 0.00002 | 1.0000 | 0.3 | 2.7 | 35555 |
| domain_grouped | no_derived | xgboost | 1.0000 | 0.0000 | 0.00000 | 1.0000 | 0.0 | 1.0 | 35555 |
| domain_grouped | url_lexical | logreg | 0.9956 | 0.0006 | 0.00048 | 0.9921 | 9.7 | 124.7 | 35555 |
| domain_grouped | url_lexical | random_forest | 0.9968 | 0.0005 | 0.00077 | 0.9949 | 15.7 | 82.0 | 35555 |
| domain_grouped | url_lexical | xgboost | 0.9971 | 0.0006 | 0.00040 | 0.9951 | 8.0 | 81.0 | 35555 |
| domain_grouped | page_content | logreg | 0.9928 | 0.0002 | 0.00760 | 0.9670 | 154.0 | 67.0 | 35555 |
| domain_grouped | page_content | random_forest | 0.9968 | 0.0004 | 0.00099 | 0.9952 | 20.0 | 76.0 | 35555 |
| domain_grouped | page_content | xgboost | 0.9974 | 0.0006 | 0.00130 | 0.9959 | 26.3 | 53.3 | 35555 |
| random | all | logreg | 0.9999 | 0.0001 | 0.00000 | 1.0000 | 0.0 | 4.3 | 35305 |
| random | all | random_forest | 1.0000 | 0.0000 | 0.00000 | 1.0000 | 0.0 | 0.0 | 35305 |
| random | all | xgboost | 1.0000 | 0.0000 | 0.00000 | 1.0000 | 0.0 | 0.0 | 35305 |
| random | no_similarity_index | logreg | 0.9991 | 0.0002 | 0.00061 | 0.9992 | 12.3 | 16.0 | 35305 |
| random | no_similarity_index | random_forest | 0.9999 | 0.0001 | 0.00003 | 0.9999 | 0.7 | 3.0 | 35305 |
| random | no_similarity_index | xgboost | 1.0000 | 0.0001 | 0.00000 | 1.0000 | 0.0 | 1.3 | 35305 |
| random | no_derived | logreg | 0.9990 | 0.0004 | 0.00071 | 0.9991 | 14.3 | 15.3 | 35305 |
| random | no_derived | random_forest | 0.9999 | 0.0001 | 0.00003 | 1.0000 | 0.7 | 3.0 | 35305 |
| random | no_derived | xgboost | 1.0000 | 0.0001 | 0.00000 | 1.0000 | 0.0 | 1.3 | 35305 |
| random | url_lexical | logreg | 0.9955 | 0.0002 | 0.00033 | 0.9920 | 6.7 | 127.0 | 35305 |
| random | url_lexical | random_forest | 0.9970 | 0.0000 | 0.00053 | 0.9951 | 10.7 | 80.0 | 35305 |
| random | url_lexical | xgboost | 0.9972 | 0.0001 | 0.00016 | 0.9954 | 3.3 | 80.0 | 35305 |
| random | page_content | logreg | 0.9928 | 0.0002 | 0.00781 | 0.9681 | 158.0 | 59.7 | 35305 |
| random | page_content | random_forest | 0.9975 | 0.0001 | 0.00102 | 0.9962 | 20.7 | 55.0 | 35305 |
| random | page_content | xgboost | 0.9979 | 0.0003 | 0.00152 | 0.9971 | 30.7 | 33.0 | 35305 |

### Share of validation rows whose domain also appears in the training set

| split | domain_overlap_with_train |
|---|---|
| domain_grouped | 0.0000 |
| random | 0.0762 |

### Results on the test set (mean over seeds; fp and fn are mean error counts)

| split | feature_set | model | f1 | f1_std | fpr | recall_at_fpr_0_1pct | fp | fn | n_eval |
|---|---|---|---|---|---|---|---|---|---|
| domain_grouped | all | logreg | 0.9999 | 0.0000 | 0.00000 | 1.0000 | 0.0 | 4.0 | 35060 |
| domain_grouped | all | random_forest | 1.0000 | 0.0000 | 0.00000 | 1.0000 | 0.0 | 1.0 | 35060 |
| domain_grouped | all | xgboost | 1.0000 | 0.0000 | 0.00000 | 1.0000 | 0.0 | 1.0 | 35060 |
| domain_grouped | no_similarity_index | logreg | 0.9993 | 0.0001 | 0.00028 | 0.9995 | 5.7 | 14.7 | 35060 |
| domain_grouped | no_similarity_index | random_forest | 0.9999 | 0.0000 | 0.00005 | 0.9999 | 1.0 | 2.7 | 35060 |
| domain_grouped | no_similarity_index | xgboost | 0.9999 | 0.0000 | 0.00003 | 1.0000 | 0.7 | 1.7 | 35060 |
| domain_grouped | no_derived | logreg | 0.9991 | 0.0001 | 0.00050 | 0.9995 | 10.0 | 15.3 | 35060 |
| domain_grouped | no_derived | random_forest | 0.9998 | 0.0001 | 0.00008 | 0.9999 | 1.7 | 3.0 | 35060 |
| domain_grouped | no_derived | xgboost | 0.9999 | 0.0000 | 0.00003 | 1.0000 | 0.7 | 1.7 | 35060 |
| domain_grouped | url_lexical | logreg | 0.9959 | 0.0003 | 0.00050 | 0.9926 | 10.0 | 113.0 | 35060 |
| domain_grouped | url_lexical | random_forest | 0.9972 | 0.0001 | 0.00084 | 0.9957 | 17.0 | 67.3 | 35060 |
| domain_grouped | url_lexical | xgboost | 0.9976 | 0.0004 | 0.00031 | 0.9961 | 6.3 | 65.3 | 35060 |
| domain_grouped | page_content | logreg | 0.9925 | 0.0007 | 0.00751 | 0.9676 | 151.7 | 73.0 | 35060 |
| domain_grouped | page_content | random_forest | 0.9966 | 0.0003 | 0.00096 | 0.9945 | 19.3 | 81.3 | 35060 |
| domain_grouped | page_content | xgboost | 0.9974 | 0.0004 | 0.00122 | 0.9962 | 24.7 | 52.3 | 35060 |
| random | all | logreg | 0.9999 | 0.0001 | 0.00000 | 1.0000 | 0.0 | 3.0 | 35306 |
| random | all | random_forest | 1.0000 | 0.0000 | 0.00000 | 1.0000 | 0.0 | 0.0 | 35306 |
| random | all | xgboost | 1.0000 | 0.0000 | 0.00000 | 1.0000 | 0.0 | 0.7 | 35306 |
| random | no_similarity_index | logreg | 0.9993 | 0.0002 | 0.00041 | 0.9995 | 8.3 | 12.0 | 35306 |
| random | no_similarity_index | random_forest | 0.9998 | 0.0001 | 0.00005 | 0.9999 | 1.0 | 3.7 | 35306 |
| random | no_similarity_index | xgboost | 0.9999 | 0.0001 | 0.00008 | 1.0000 | 1.7 | 2.0 | 35306 |
| random | no_derived | logreg | 0.9993 | 0.0002 | 0.00040 | 0.9994 | 8.0 | 14.0 | 35306 |
| random | no_derived | random_forest | 0.9998 | 0.0001 | 0.00008 | 0.9999 | 1.7 | 4.0 | 35306 |
| random | no_derived | xgboost | 0.9999 | 0.0001 | 0.00005 | 1.0000 | 1.0 | 1.3 | 35306 |
| random | url_lexical | logreg | 0.9961 | 0.0000 | 0.00030 | 0.9929 | 6.0 | 112.0 | 35306 |
| random | url_lexical | random_forest | 0.9972 | 0.0002 | 0.00069 | 0.9958 | 14.0 | 69.0 | 35306 |
| random | url_lexical | xgboost | 0.9977 | 0.0002 | 0.00021 | 0.9963 | 4.3 | 64.0 | 35306 |
| random | page_content | logreg | 0.9930 | 0.0007 | 0.00723 | 0.9686 | 146.3 | 66.3 | 35306 |
| random | page_content | random_forest | 0.9975 | 0.0002 | 0.00092 | 0.9963 | 18.7 | 58.0 | 35306 |
| random | page_content | xgboost | 0.9980 | 0.0004 | 0.00119 | 0.9974 | 24.0 | 37.3 | 35306 |

### Share of test rows whose domain also appears in the training set

| split | domain_overlap_with_train |
|---|---|
| domain_grouped | 0.0000 |
| random | 0.0760 |