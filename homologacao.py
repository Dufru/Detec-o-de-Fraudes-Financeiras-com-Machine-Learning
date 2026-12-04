"""Homologacao: cenarios de teste (esperado x obtido) e evidencias para o relatorio.

Pre-requisito: ter gerado o modelo com
    python mineracao.py --dados data/creditcard.csv

Uso (da raiz do projeto):
    python homologacao.py --dados data/creditcard.csv

Saidas em reports/:
    homologacao.md                  tabela esperado x obtido + estrutura de dados do pipeline
    homologacao.csv                 mesma tabela, para o relatorio
    homologacao_resultados.png      print pronto da tabela
    homologacao_latencia.png        histograma do tempo de resposta por transacao
"""
import argparse
import json
import os
import textwrap
import time

import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.features import carregar_dados, preparar_dados, balancear_treino

# Mesmos limites padrao do app.py (sliders da barra lateral)
LIMIAR_REVISAO = 0.30
LIMIAR_BLOQUEIO = 0.70

QTD_LEGITIMAS = 200
SEMENTE = 42


def decidir(risco):
    if risco >= LIMIAR_BLOQUEIO:
        return 'BLOQUEAR'
    if risco >= LIMIAR_REVISAO:
        return 'REVISAO'
    return 'APROVAR'


def calcular_risco(valores, pacote):
    """Mesma logica do app.py: escalona Amount/Hour, ordena colunas e preve."""
    tabela = pd.DataFrame([valores])
    tabela[['Amount', 'Hour']] = pacote['scaler'].transform(tabela[['Amount', 'Hour']])
    tabela = tabela[pacote['colunas']]
    return float(pacote['modelo'].predict_proba(tabela)[0][1])


def dividir_teste(df):
    """Reproduz o conjunto de teste do app.py (valores brutos, sem escalonar)."""
    df = df.copy()
    df['Hour'] = (df['Time'] / 3600) % 24
    x = df.drop(columns=['Class', 'Time'])
    y = df['Class']
    _, x_test, _, y_test = train_test_split(x, y, test_size=0.20, random_state=42, stratify=y)
    teste = x_test.copy()
    teste['Class'] = y_test
    return teste


def transacao(linha, colunas):
    return {c: float(linha[c]) for c in colunas}


def resumo_pipeline(df):
    """Estrutura de dados do pipeline (para o relatorio final)."""
    x_train, x_test, y_train, y_test, scaler = preparar_dados(df)
    resumo = {
        'linhas_base': len(df),
        'fraudes_base': int(df['Class'].sum()),
        'pct_fraude_base': float(df['Class'].mean() * 100),
        'colunas_modelo': list(x_train.columns),
        'treino_linhas': len(x_train),
        'treino_fraudes': int(y_train.sum()),
        'teste_linhas': len(x_test),
        'teste_fraudes': int(y_test.sum()),
        'scaler': {
            'Amount': {'media': float(scaler.mean_[0]), 'desvio': float(scaler.scale_[0])},
            'Hour': {'media': float(scaler.mean_[1]), 'desvio': float(scaler.scale_[1])},
        },
    }
    try:
        x_res, y_res = balancear_treino(x_train, y_train)
        resumo['smote'] = {
            'linhas': len(x_res),
            'legitimas': int((y_res == 0).sum()),
            'fraudes': int((y_res == 1).sum()),
        }
    except Exception as erro:
        resumo['smote'] = {'erro': type(erro).__name__ + ': ' + str(erro)}
    return resumo


def montar_resultado(codigo, cenario, esperado, obtido, ok):
    if ok is None:
        status = 'NAO EXECUTADO'
    else:
        status = 'APROVADO' if ok else 'REPROVADO'
    return {'ID': codigo, 'Cenario': cenario, 'Esperado': esperado, 'Obtido': obtido, 'Status': status}


def rodar_cenarios(pacote, teste, caminho_metricas, limite_ms):
    colunas = [c for c in pacote['colunas']]
    resultados = []
    latencias = []

    legitimas = teste[teste['Class'] == 0]
    fraudes = teste[teste['Class'] == 1]

    # C1 - transacoes legitimas
    if len(legitimas) > 0:
        amostra = legitimas.sample(min(QTD_LEGITIMAS, len(legitimas)), random_state=SEMENTE)
        decisoes = [decidir(calcular_risco(transacao(l, colunas), pacote)) for _, l in amostra.iterrows()]
        aprovadas = sum(d == 'APROVAR' for d in decisoes)
        pct = aprovadas / len(decisoes) * 100
        resultados.append(montar_resultado(
            'C1', 'Transacoes legitimas reais do conjunto de teste (' + str(len(decisoes)) + ' sorteadas)',
            'Ao menos 95% aprovadas (risco < ' + str(LIMIAR_REVISAO) + ')',
            str(aprovadas) + ' de ' + str(len(decisoes)) + ' aprovadas (' + format(pct, '.1f') + '%)',
            pct >= 95))
    else:
        resultados.append(montar_resultado('C1', 'Transacoes legitimas', 'Ao menos 95% aprovadas',
                                           'Nao ha legitimas no teste', None))

    # C2 - fraudes
    if len(fraudes) > 0:
        decisoes = [decidir(calcular_risco(transacao(l, colunas), pacote)) for _, l in fraudes.iterrows()]
        sinalizadas = sum(d != 'APROVAR' for d in decisoes)
        bloqueadas = sum(d == 'BLOQUEAR' for d in decisoes)
        pct = sinalizadas / len(decisoes) * 100
        resultados.append(montar_resultado(
            'C2', 'Fraudes reais do conjunto de teste (todas: ' + str(len(decisoes)) + ')',
            'Ao menos 80% sinalizadas (revisao ou bloqueio, risco >= ' + str(LIMIAR_REVISAO) + ')',
            str(sinalizadas) + ' de ' + str(len(decisoes)) + ' sinalizadas (' + format(pct, '.1f') + '%), '
            + str(bloqueadas) + ' bloqueadas direto',
            pct >= 80))
    else:
        resultados.append(montar_resultado('C2', 'Fraudes reais do teste', 'Ao menos 80% sinalizadas',
                                           'Nao ha fraudes no teste (use o creditcard.csv completo)', None))

    # C3 - latencia por transacao (escalonar + prever, como no app)
    base_latencia = teste.sample(min(200, len(teste)), random_state=SEMENTE)
    calcular_risco(transacao(base_latencia.iloc[0], colunas), pacote)  # aquecimento
    for _, linha in base_latencia.iterrows():
        valores = transacao(linha, colunas)
        inicio = time.perf_counter()
        calcular_risco(valores, pacote)
        latencias.append((time.perf_counter() - inicio) * 1000)
    mediana = float(np.median(latencias))
    p95 = float(np.percentile(latencias, 95))
    resultados.append(montar_resultado(
        'C3', 'Tempo de resposta por transacao (' + str(len(latencias)) + ' chamadas individuais)',
        'p95 abaixo de ' + format(limite_ms, '.0f') + ' ms',
        'mediana ' + format(mediana, '.1f') + ' ms | p95 ' + format(p95, '.1f') + ' ms | maximo '
        + format(max(latencias), '.1f') + ' ms',
        p95 < limite_ms))

    # C4 - determinismo (usa uma fraude como exemplo: risco nao trivial; sem fraudes, a 1a linha)
    base_exemplo = fraudes if len(fraudes) > 0 else teste
    exemplo = transacao(base_exemplo.iloc[0], colunas)
    r1 = calcular_risco(exemplo, pacote)
    r2 = calcular_risco(exemplo, pacote)
    resultados.append(montar_resultado(
        'C4', 'Mesma transacao enviada duas vezes', 'Mesmo risco nas duas chamadas',
        format(r1 * 100, '.4f') + '% e ' + format(r2 * 100, '.4f') + '%', r1 == r2))

    # C5 - ordem dos campos
    embaralhado = dict(reversed(list(exemplo.items())))
    r3 = calcular_risco(embaralhado, pacote)
    resultados.append(montar_resultado(
        'C5', 'Mesma transacao com os campos em outra ordem', 'Mesmo risco da ordem original',
        format(r1 * 100, '.4f') + '% (original) e ' + format(r3 * 100, '.4f') + '% (embaralhada)',
        abs(r1 - r3) < 1e-12))

    # C6 - valores limite
    casos = {
        'valor 0, hora 0:00': ('Amount', 0.0, 'Hour', 0.0),
        'valor 1.000.000, hora 23:59': ('Amount', 1000000.0, 'Hour', 23 + 59 / 60),
    }
    obtidos = []
    ok_limites = True
    for nome, (c1, v1, c2, v2) in casos.items():
        valores = dict(exemplo)
        valores[c1] = v1
        valores[c2] = v2
        try:
            risco = calcular_risco(valores, pacote)
            valido = 0.0 <= risco <= 1.0
            obtidos.append(nome + ' -> ' + format(risco * 100, '.1f') + '%')
            ok_limites = ok_limites and valido
        except Exception as erro:
            obtidos.append(nome + ' -> ERRO ' + type(erro).__name__)
            ok_limites = False
    resultados.append(montar_resultado(
        'C6', 'Valores extremos de valor e hora', 'Probabilidade entre 0% e 100%, sem erro',
        '; '.join(obtidos), ok_limites))

    # C7 e C8 - consistencia com metricas.json
    if os.path.exists(caminho_metricas):
        with open(caminho_metricas, encoding='utf-8') as arquivo:
            registro = json.load(arquivo)
        melhor = registro['melhor_modelo']
        m = registro['metricas'][melhor]
        mc = m['matriz_confusao']
        resultados.append(montar_resultado(
            'C7', 'Recall do melhor modelo (' + melhor + ') gravado em metricas.json',
            'Recall de pelo menos 80%', 'Recall de ' + format(m['recall'] * 100, '.1f') + '%',
            m['recall'] >= 0.80))
        total = mc['tn'] + mc['fp'] + mc['fn'] + mc['tp']
        resultados.append(montar_resultado(
            'C8', 'Matriz de confusao do melhor modelo cobre todo o conjunto de teste',
            'Soma da matriz = ' + str(len(teste)) + ' transacoes de teste',
            'Soma = ' + str(total) + ' (tn ' + str(mc['tn']) + ', fp ' + str(mc['fp'])
            + ', fn ' + str(mc['fn']) + ', tp ' + str(mc['tp']) + ')',
            total == len(teste)))
    else:
        for codigo in ('C7', 'C8'):
            resultados.append(montar_resultado(codigo, 'Conferencia com metricas.json', 'Arquivo existente',
                                               caminho_metricas + ' nao encontrado', None))

    return resultados, latencias


def salvar_png_tabela(tabela, caminho):
    cores = {'APROVADO': '#c8e6c9', 'REPROVADO': '#ffcdd2', 'NAO EXECUTADO': '#eeeeee'}
    celulas = []
    for _, linha in tabela.iterrows():
        celulas.append([
            linha['ID'],
            textwrap.fill(linha['Cenario'], 34),
            textwrap.fill(linha['Esperado'], 30),
            textwrap.fill(linha['Obtido'], 38),
            linha['Status'],
        ])
    figura, eixo = plt.subplots(figsize=(15, 1.0 + 0.85 * len(celulas)))
    eixo.axis('off')
    grade = eixo.table(cellText=celulas,
                       colLabels=['ID', 'Cenario', 'Esperado', 'Obtido', 'Status'],
                       colWidths=[0.04, 0.27, 0.24, 0.31, 0.12],
                       loc='center', cellLoc='left')
    grade.auto_set_font_size(False)
    grade.set_fontsize(9)
    grade.scale(1, 3.0)
    for (linha, coluna), celula in grade.get_celld().items():
        if linha == 0:
            celula.set_facecolor('#37474f')
            celula.get_text().set_color('white')
            celula.get_text().set_weight('bold')
        elif coluna == 4:
            celula.set_facecolor(cores[celulas[linha - 1][4]])
    eixo.set_title('Homologacao - cenarios de teste: esperado x obtido', fontsize=12, pad=12)
    figura.savefig(caminho, dpi=150, bbox_inches='tight')
    plt.close(figura)


def salvar_png_latencia(latencias, limite_ms, caminho):
    plt.figure(figsize=(7, 4.5))
    plt.hist(latencias, bins=30, color='#1976d2')
    plt.axvline(np.median(latencias), color='orange', linestyle='--',
                label='mediana ' + format(np.median(latencias), '.1f') + ' ms')
    plt.axvline(np.percentile(latencias, 95), color='red', linestyle='--',
                label='p95 ' + format(np.percentile(latencias, 95), '.1f') + ' ms')
    plt.axvline(limite_ms, color='gray', linestyle=':', label='limite ' + format(limite_ms, '.0f') + ' ms')
    plt.xlabel('Tempo para analisar uma transacao (ms)')
    plt.ylabel('Quantidade de transacoes')
    plt.title('Tempo de resposta por transacao')
    plt.legend()
    plt.savefig(caminho, dpi=150, bbox_inches='tight')
    plt.close()


def salvar_markdown(tabela, resumo, caminho):
    linhas = ['# Homologacao - cenarios de teste', '']
    linhas.append('## Esperado x obtido')
    linhas.append('')
    linhas.append('| ID | Cenario | Esperado | Obtido | Status |')
    linhas.append('|----|---------|----------|--------|--------|')
    for _, l in tabela.iterrows():
        linhas.append('| ' + ' | '.join([l['ID'], l['Cenario'], l['Esperado'], l['Obtido'], l['Status']]) + ' |')
    linhas.append('')
    linhas.append('Regras de decisao usadas: aprovar abaixo de ' + format(LIMIAR_REVISAO, '.2f')
                  + ', revisao manual a partir de ' + format(LIMIAR_REVISAO, '.2f')
                  + ', bloqueio a partir de ' + format(LIMIAR_BLOQUEIO, '.2f') + ' (mesmos padroes do app.py).')
    linhas.append('')
    linhas.append('## Estrutura de dados do pipeline')
    linhas.append('')
    linhas.append('| Etapa | Resultado |')
    linhas.append('|-------|-----------|')
    linhas.append('| Base original | ' + str(resumo['linhas_base']) + ' transacoes, '
                  + str(resumo['fraudes_base']) + ' fraudes (' + format(resumo['pct_fraude_base'], '.3f') + '%) |')
    linhas.append('| Engenharia de atributos | Hour = (Time / 3600) % 24; coluna Time removida |')
    linhas.append('| Colunas do modelo (' + str(len(resumo['colunas_modelo'])) + ') | '
                  + ', '.join(resumo['colunas_modelo']) + ' |')
    linhas.append('| Treino (80%) | ' + str(resumo['treino_linhas']) + ' linhas, '
                  + str(resumo['treino_fraudes']) + ' fraudes |')
    linhas.append('| Teste (20%) | ' + str(resumo['teste_linhas']) + ' linhas, '
                  + str(resumo['teste_fraudes']) + ' fraudes |')
    sc = resumo['scaler']
    linhas.append('| StandardScaler (ajustado so no treino) | Amount: media ' + format(sc['Amount']['media'], '.4f')
                  + ', desvio ' + format(sc['Amount']['desvio'], '.4f') + '; Hour: media '
                  + format(sc['Hour']['media'], '.4f') + ', desvio ' + format(sc['Hour']['desvio'], '.4f') + ' |')
    if 'erro' in resumo['smote']:
        linhas.append('| SMOTE (somente no treino) | Nao executado: ' + resumo['smote']['erro'] + ' |')
    else:
        s = resumo['smote']
        linhas.append('| SMOTE (somente no treino) | ' + str(s['linhas']) + ' linhas: '
                      + str(s['legitimas']) + ' legitimas e ' + str(s['fraudes']) + ' fraudes |')
    linhas.append('')
    with open(caminho, 'w', encoding='utf-8') as arquivo:
        arquivo.write('\n'.join(linhas))


def main(args):
    os.makedirs(args.saida, exist_ok=True)

    if not os.path.exists(args.modelo):
        print('Modelo nao encontrado. Rode primeiro: python mineracao.py --dados ' + args.dados)
        raise SystemExit(1)

    pacote = joblib.load(args.modelo)
    df = carregar_dados(args.dados)
    teste = dividir_teste(df)

    print('Modelo em uso:', pacote['nome'])
    print('Base:', len(df), 'linhas | Teste:', len(teste), 'linhas | Fraudes no teste:', int(teste['Class'].sum()))
    if df['Class'].sum() < 50:
        print('AVISO: poucas fraudes na base (amostra?). Use o creditcard.csv completo para a entrega.')

    resultados, latencias = rodar_cenarios(pacote, teste, args.metricas, args.limite_ms)
    tabela = pd.DataFrame(resultados)
    resumo = resumo_pipeline(df)

    print()
    print(tabela.to_string(index=False))

    tabela.to_csv(os.path.join(args.saida, 'homologacao.csv'), index=False, encoding='utf-8')
    salvar_markdown(tabela, resumo, os.path.join(args.saida, 'homologacao.md'))
    salvar_png_tabela(tabela, os.path.join(args.saida, 'homologacao_resultados.png'))
    salvar_png_latencia(latencias, args.limite_ms, os.path.join(args.saida, 'homologacao_latencia.png'))

    aprovados = int((tabela['Status'] == 'APROVADO').sum())
    print('\nResumo:', aprovados, 'de', len(tabela), 'cenarios aprovados.')
    print('Evidencias salvas em', args.saida)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--dados', default='data/creditcard.csv')
    parser.add_argument('--modelo', default='models/melhor_modelo.joblib')
    parser.add_argument('--metricas', default='reports/metricas.json')
    parser.add_argument('--saida', default='reports')
    parser.add_argument('--limite-ms', type=float, default=100.0)
    main(parser.parse_args())
