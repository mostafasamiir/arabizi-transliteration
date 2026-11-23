Computer Engineering Department 

Faculty of Engineering Fall 2026 Cairo University 

**Natural Language Processing** 

**Project Document** 

**Project Description** 

With the increasing use of social media and informal online communication, many Egyptian  Arabic speakers write Arabic using Latin letters and numerals, commonly known as Arabizi  or Franco-Arabic. Unlike standardized writing systems, Arabizi does not follow a single  spelling convention: the same Arabic word can be written in several ways, and symbols  such as 3, 7, and 2 may represent Arabic sounds. These variations make automatic  conversion into Arabic script a challenging natural language processing task. 

The goal of this project is to develop an NLP system that takes Egyptian Arabizi text and  produces its corresponding Egyptian Arabic text in Arabic script. The system should  preserve the original dialect and meaning rather than translate the input into Modern  Standard Arabic. Students will investigate character-level, word-level, and contextual  information to resolve spelling variations and ambiguous transliterations. 

**Dataset Description** 

The dataset contains paired Egyptian Arabizi (Franco) texts and their corresponding  Egyptian Arabic-script texts. Each example is identified by an ID and includes the input and  its target output. 

The provided dataset contains the following columns: 

• ID: A unique numeric identifier within the distributed file. 

• Franco: The input text written in Arabizi (Latin characters and numerals). • Egyptian: The corresponding Egyptian Arabic text written in Arabic script. The dataset is as follows: 

• Training dataset (dataset.csv): 542,947 paired examples. You are required to create  your own development split for model selection. 

• You are **NOT ALLOWED** to use an external dataset. This will result in a **ZERO** grade  
**Input and Output Examples** 

Below are a few examples illustrating the target transliteration task: 

| No.  | Input (Arabizi)  | Expected Output (Arabic Script) |
| :---- | :---- | ----- |
| 1  | ana 3ayza aroo7 el gam3a |  الجامعة أروح عايزة أنا |
| 2  | enta 3amel eh? |  إيه؟ عامل أنت |
| 3  | ana mesh fahma el mawdoo3 |  الموضوع فاهمة مش أنا |
| 4  | momken tes3edny? |  تساعدني؟ ممكن |

**Project Pipeline** 

Your task is to build a system that takes only the Franco text as input and generates its  corresponding Egyptian Arabic-script text. The following phases must be included in your  pipeline: 

**1\. Data Preprocessing:** Clean and prepare the paired text while preserving information  required for transliteration. This includes examining whitespace, punctuation,  inconsistent capitalization, spelling variants, and Arabizi numerals. Feel free to choose  your tokenization and normalization strategies, but you must justify them and avoid  removing meaningful numerals such as 2, 3, 5, and 7\. 

**2\. Feature Extraction:** You are required to experiment with **at least three different  feature representations**, for example character n-grams, word-level features, one-hot  encoding, character/word embeddings, and trainable embeddings. Contextual features  and character-to-word combinations are encouraged. Investigate whether character 

level features are more suitable than word-level representations for the transliteration  task. 

**3\. Model Building:** You must implement **at least two different models** (e.g., RNN,  LSTM, etc.). Train using the provided training examples and compare performance on  your development split. You are free to propose a different modeling pipeline if properly  justified. 

**4\. Model Testing:** Use the selected best-performing system to produce Egyptian Arabic script predictions for the hidden Franco test set.  
**Grading Criteria** 

This is a competitive project. The teams will be ranked based on the scores. You will be  provided with the test set only **ONE DAY** before the final delivery The ranking metric will be  **Character Error Rate (CER)**, for which lower values are better. **Word Error Rate (WER)  and exact-match accuracy** will also be reported to provide complementary evaluation of  transliteration quality. 

The overall grading will depend on the following: 

1\. Team rank on the hidden test set (CER). 

2\. The approach followed, including: 

a. Data preprocessing and normalization choices. 

b. Feature extraction (at least three representations). 

c. The trained models (at least two different models). 

d. Experimental comparisons and error analysis (CER, WER, and exact-match  accuracy). 

e. Each team member’s understanding of the project 

3\. Workload division among team members. 

**Project Schedule** 

• Project Document Release: Week 6\. 

• Final Delivery: Week 13 (date to be announced). 

**Project Instructions** 

• You will work in teams of 4\. 

• Your final submission only will be considered for the ranking process. • There is a penalty for late submissions. 

• Any sign of cheating or plagiarism or using an external dataset will not  be tolerated and will be graded **ZERO** in the project.  
**Final Deliverables** 

1\. Final Project Document containing the following: 

a. Project pipeline and detailed explanation of its phases. 

b. Data preprocessing and feature extraction methods. 

c. Model architectures, training procedures, and development-set selection. 

d. Evaluation: CER, WER, and exact-match accuracy for the experiments  performed. 

e. Final model selection and the reasons for choosing it. 

2\. Code: All scripts and notebooks required to preprocess the data, train the models,  evaluate them, and generate submissions. 

3\. Final Models: The trained weights/checkpoints for the model used in the final  submission, saved in the framework's default format. 

4\. Working Demo: A demo that accepts an Egyptian Arabizi sentence and displays the  corresponding Egyptian Arabic-script output.