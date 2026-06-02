# LSTM Language Model API



REST API for text generation using a trained LSTM language model.



## Build Docker image



```bash

docker build -t lstm-language-api .

```



## Run container



```bash

docker run -p 8000:8000 lstm-language-api

```



## Open API documentation



```

http://localhost:8000/docs

```



## Health endpoint



```

GET /health

```



## Generate text



```

POST /generate

```



Example JSON:



```json

{

  "prompt": "she was persuaded that",

  "max_length": 50,

  "temperature": 0.5,

  "top_k": 10

}

```
