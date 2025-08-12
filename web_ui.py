from fastapi import FastAPI, Request, Form
from fastapi.responses import HTMLResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pathlib import Path
import json
import os

QUESTIONS_FILE = os.environ.get('QUESTIONS_FILE', './human/questions.jsonl')
ANSWERS_FILE = os.environ.get('ANSWERS_FILE', './human/answers.jsonl')

app = FastAPI()
app.mount('/static', StaticFiles(directory='static'), name='static')
templates = Jinja2Templates(directory='templates')


def load_jsonl(path: str):
    p = Path(path)
    if not p.exists():
        return []
    out = []
    with p.open('r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            out.append(json.loads(line))
    return out


def save_answers(path: str, answers_list):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open('w', encoding='utf-8') as f:
        for a in answers_list:
            f.write(json.dumps(a, ensure_ascii=False) + '\n')


@app.get('/', response_class=HTMLResponse)
async def index(request: Request):
    questions = load_jsonl(QUESTIONS_FILE)
    answers = {int(item['id']): item.get('answer','') for item in load_jsonl(ANSWERS_FILE)}
    return templates.TemplateResponse('index.html', {'request': request, 'questions': questions, 'answers': answers})


@app.post('/submit')
async def submit(request: Request):
    form = await request.form()
    # collect answers with keys like answer_{id}
    answers = []
    for key, val in form.items():
        if not key.startswith('answer_'):
            continue
        try:
            qid = int(key.split('_',1)[1])
        except:
            continue
        answers.append({'id': qid, 'answer': val.strip()})
    # sort by id and save
    answers = sorted(answers, key=lambda x: x['id'])
    save_answers(ANSWERS_FILE, answers)
    return RedirectResponse(url='/', status_code=303)


@app.get('/download_answers')
async def download_answers():
    # simple download link for answers file
    p = Path(ANSWERS_FILE)
    if not p.exists():
        return {'error': 'answers file not found'}
    return {'path': str(p.resolve())}


if __name__ == '__main__':
    import uvicorn
    uvicorn.run(app, host='0.0.0.0', port=8081)