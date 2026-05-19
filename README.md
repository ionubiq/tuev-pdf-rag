The purpose of the app is to answer the questions based on the contents of the TÜV report.

To be able to use the app add the `.env` file to the root directory with the OpenAI API key specified like this:

```
OPENAI_API_KEY=sk-proj-...
```

Then run
```
docker compose up 
```

The app interface should be available at `http://0.0.0.0:8000`.