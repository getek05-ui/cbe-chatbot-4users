#!/usr/bin/env python
# coding: utf-8

# CBE_ChatBot

# In[ ]:


from flask import Flask, request, jsonify, render_template_string
import os
import json
import numpy as np
import random
import pickle
import re

from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences

# ==========================================================
# APP SETUP
# ==========================================================
app = Flask(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.getcwd()

MODEL_PATH = os.path.join(BASE_DIR, "BiLSTM.keras")
TOKENIZER_PATH = os.path.join(BASE_DIR, "tokenizer.pkl")
LABEL_ENCODER_PATH = os.path.join(BASE_DIR, "label_encoder.pkl")
INTENTS_PATH = os.path.join(BASE_DIR, "aligned_bilingual_intents.json")

MAX_LEN = 20
CONFIDENCE_THRESHOLD = 0.60


# ==========================================================
# LOAD MODEL AND RESOURCES
# ==========================================================
model = load_model(MODEL_PATH)

with open(TOKENIZER_PATH, "rb") as f:
    tokenizer = pickle.load(f)

with open(LABEL_ENCODER_PATH, "rb") as f:
    label_encoder = pickle.load(f)

with open(INTENTS_PATH, "r", encoding="utf-8") as f:
    intents_data = json.load(f)


# ==========================================================
# LOGIC FUNCTIONS
# ==========================================================
def detect_language(text):
    return "amharic" if re.search(r"[\u1200-\u137F]", text) else "english"


def is_amharic(text):
    return bool(re.search(r"[\u1200-\u137F]", text))


def clean_text(text, lang):
    text = text.lower()

    if lang == "amharic":
        text = re.sub(r"[^\u1200-\u137F\s]", "", text)
    else:
        text = re.sub(r"[^a-zA-Z\s]", "", text)

    return re.sub(r"\s+", " ", text).strip()


def predict_intent(text):

    lang = detect_language(text)

    cleaned = clean_text(text, lang)

    seq = tokenizer.texts_to_sequences([cleaned])

    padded = pad_sequences(
        seq,
        maxlen=MAX_LEN,
        truncating="post"
    )

    prediction = model.predict(
        padded,
        verbose=0
    )[0]

    confidence = float(np.max(prediction))

    tag = label_encoder.inverse_transform(
        [np.argmax(prediction)]
    )[0]


    if confidence < CONFIDENCE_THRESHOLD:
        return (
            "Sorry, I didn't understand."
            if lang == "english"
            else "ይቅርታ፣ አልገባኝም።"
        )


    for intent in intents_data["intents"]:

        if intent["tag"] == tag:

            responses = intent.get("responses", [])

            if lang == "amharic":
                filtered = [
                    r for r in responses
                    if is_amharic(r)
                ]
            else:
                filtered = [
                    r for r in responses
                    if not is_amharic(r)
                ]

            return random.choice(filtered) if filtered else random.choice(responses)


    return "Sorry, no response found."



# ==========================================================
# HOME ROUTE
# ==========================================================
@app.route("/")
def home():

    return render_template_string("""

<!DOCTYPE html>
<html>

<head>

<title>CBE Chatbot</title>


<style>

body{
    font-family:Arial;
    margin:0;
    background:#f1f3f6;
}


/* CHAT WINDOW */

.chat-widget{

    position:fixed;
    bottom:20px;
    right:20px;

    width:330px;
    height:500px;

    background:white;

    border-radius:15px;

    box-shadow:
    0 10px 30px rgba(0,0,0,0.2);

    display:flex;

    flex-direction:column;

    overflow:hidden;

    transition:0.3s;

}


/* MAXIMIZED MODE */

.chat-widget.maximized{

    width:90%;
    height:90%;

    bottom:5%;
    right:5%;

}


/* HEADER */

.chat-header{

    background:#1565c0;

    color:white;

    padding:12px;

    display:flex;

    justify-content:space-between;

    align-items:center;

    font-weight:bold;

}


.header-buttons button{

    background:transparent;

    border:none;

    color:white;

    font-size:18px;

    cursor:pointer;

    margin-left:8px;

}



/* CHAT BODY */

.chat-body{

    flex:1;

    padding:15px;

    overflow-y:auto;

}



.chat-footer{

    display:flex;

    border-top:1px solid #ddd;

    padding:5px;

}


.chat-footer input{

    flex:1;

    padding:10px;

    border:none;

    outline:none;

}


.chat-footer button{

    background:#1565c0;

    color:white;

    border:none;

    padding:10px 15px;

    cursor:pointer;

}



.msg-container{

    margin-bottom:15px;

}



.user{

    text-align:right;

}


.bot{

    text-align:left;

}


.user span{

    background:#1e88e5;

    color:white;

    padding:8px 12px;

    border-radius:15px 15px 0 15px;

    display:inline-block;

}


.bot span{

    background:#e0e0e0;

    padding:8px 12px;

    border-radius:15px 15px 15px 0;

    display:inline-block;

}



#typing{

    display:none;

    font-size:12px;

    color:#777;

    font-style:italic;

}



/* OPEN BUTTON */

.open-btn{

    display:none;

    position:fixed;

    right:20px;

    bottom:20px;

    background:#1565c0;

    color:white;

    border:none;

    border-radius:50%;

    width:60px;

    height:60px;

    font-size:25px;

    cursor:pointer;

}


</style>

</head>


<body>



<div class="chat-widget" id="widget">


<div class="chat-header">

<span>CBE Chatbot</span>


<div class="header-buttons">

<button onclick="clearChat()">🗑</button>

<button onclick="maximizeChat()">⛶</button>

<button onclick="closeChat()">✖</button>

</div>


</div>




<div class="chat-body" id="chat">


<div id="typing">
Bot is typing...
</div>


</div>



<div class="chat-footer">


<input id="msg"
placeholder="Type message..."
onkeypress="if(event.keyCode==13) send()">


<button onclick="send()">➤</button>


</div>



</div>



<button class="open-btn" id="openBtn"
onclick="openChat()">
💬
</button>





<script>


async function send(){


let input=document.getElementById("msg");

let msg=input.value;


if(!msg)
return;



let chat=document.getElementById("chat");

let typing=document.getElementById("typing");



chat.innerHTML +=

"<div class='msg-container user'><span>"
+msg+
"</span></div>";



input.value="";



typing.style.display="block";


chat.scrollTop=chat.scrollHeight;



let response=await fetch("/chat",{

method:"POST",

headers:{
"Content-Type":"application/json"
},

body:JSON.stringify({
message:msg
})

});



let data=await response.json();



typing.style.display="none";



chat.innerHTML +=

"<div class='msg-container bot'><span>"
+data.reply+
"</span></div>";



chat.scrollTop=chat.scrollHeight;


}





function clearChat(){

let chat=document.getElementById("chat");

chat.innerHTML="<div id='typing'>Bot is typing...</div>";

}



function maximizeChat(){

let widget=document.getElementById("widget");

widget.classList.toggle("maximized");

}



function closeChat(){

document.getElementById("widget").style.display="none";

document.getElementById("openBtn").style.display="block";

}



function openChat(){

document.getElementById("widget").style.display="flex";

document.getElementById("openBtn").style.display="none";

}



</script>



</body>

</html>

""")



# ==========================================================
# CHAT API
# ==========================================================
@app.route("/chat", methods=["POST"])
def chat():

    user_msg=request.json.get("message","")

    return jsonify({
        "reply":predict_intent(user_msg)
    })



# ==========================================================
# RUN APPLICATION
# ==========================================================
# ==========================================================
# RUN APPLICATION
# ==========================================================
if __name__ == "__main__":

    port = int(os.environ.get("PORT", 5000))

    app.run(
        host="0.0.0.0",
        port=port,
        debug=False,
        use_reloader=False
    )


# In[ ]:




