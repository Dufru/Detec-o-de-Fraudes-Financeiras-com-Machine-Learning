"""Testes automatizados do pipeline de dados (src/features.py).

Rodar da raiz do projeto:
    python -m pytest tests -v
"""
import numpy as np
import pandas as pd
import pytest

from src.features import preparar_dados, balancear_treino

COLUNAS_V = ['V' + str(i) for i in range(1, 29)]


def criar_df(n=400, fraudes=40, seed=0):
    """Base sintetica com o mesmo formato do creditcard.csv."""
    rng = np.random.default_rng(seed)
    dados = {'Time': np.sort(rng.integers(0, 172800, n)).astype(float)}
    for coluna in COLUNAS_V:
        dados[coluna] = rng.normal(size=n)
    dados['Amount'] = rng.gamma(2.0, 50.0, n)
    classe = np.zeros(n, dtype=int)
    classe[:fraudes] = 1
    rng.shuffle(classe)
    dados['Class'] = classe
    return pd.DataFrame(dados)


@pytest.fixture
def df():
    return criar_df()


@pytest.fixture
def preparado(df):
    return preparar_dados(df)


class TestPrepararDados:
    def test_cria_hour_e_remove_time(self, preparado):
        x_train, x_test, _, _, _ = preparado
        for x in (x_train, x_test):
            assert 'Hour' in x.columns
            assert 'Time' not in x.columns

    def test_class_nao_fica_nas_features(self, preparado):
        x_train, x_test, _, _, _ = preparado
        assert 'Class' not in x_train.columns
        assert 'Class' not in x_test.columns

    def test_hour_segue_a_formula_e_fica_entre_0_e_24(self, df, preparado):
        x_train, _, _, _, scaler = preparado
        bruto = scaler.inverse_transform(x_train[['Amount', 'Hour']])
        hora_obtida = bruto[:, 1]
        hora_esperada = (df.loc[x_train.index, 'Time'] / 3600) % 24
        np.testing.assert_allclose(hora_obtida, hora_esperada.values, atol=1e-9)
        assert hora_obtida.min() >= 0
        assert hora_obtida.max() < 24

    def test_divisao_80_20(self, df, preparado):
        x_train, x_test, y_train, y_test, _ = preparado
        assert len(x_test) == int(len(df) * 0.20)
        assert len(x_train) + len(x_test) == len(df)
        assert len(x_train) == len(y_train)
        assert len(x_test) == len(y_test)

    def test_split_estratificado_mantem_proporcao_de_fraudes(self, df, preparado):
        _, _, y_train, y_test, _ = preparado
        proporcao = df['Class'].mean()
        assert y_train.mean() == pytest.approx(proporcao, abs=0.01)
        assert y_test.mean() == pytest.approx(proporcao, abs=0.01)
        assert y_train.sum() + y_test.sum() == df['Class'].sum()

    def test_treino_e_teste_nao_se_sobrepoem(self, preparado):
        x_train, x_test, _, _, _ = preparado
        assert set(x_train.index).isdisjoint(set(x_test.index))

    def test_scaler_deixa_treino_com_media_0_e_desvio_1(self, preparado):
        x_train, _, _, _, _ = preparado
        for coluna in ['Amount', 'Hour']:
            assert x_train[coluna].mean() == pytest.approx(0, abs=1e-9)
            assert x_train[coluna].std(ddof=0) == pytest.approx(1, abs=1e-9)

    def test_scaler_ajustado_so_no_treino_sem_vazamento(self, df, preparado):
        """O teste deve ser transformado com media/desvio do TREINO (transform, nao fit)."""
        x_train, x_test, _, _, scaler = preparado
        bruto_treino = df.loc[x_train.index, 'Amount']
        assert scaler.mean_[0] == pytest.approx(bruto_treino.mean())

        bruto_teste = df.loc[x_test.index, 'Amount']
        esperado = (bruto_teste - scaler.mean_[0]) / scaler.scale_[0]
        np.testing.assert_allclose(x_test['Amount'].values, esperado.values, atol=1e-9)

    def test_colunas_v_nao_sao_alteradas(self, df, preparado):
        x_train, x_test, _, _, _ = preparado
        pd.testing.assert_frame_equal(x_train[COLUNAS_V], df.loc[x_train.index, COLUNAS_V])
        pd.testing.assert_frame_equal(x_test[COLUNAS_V], df.loc[x_test.index, COLUNAS_V])

    def test_nao_altera_o_dataframe_original(self, df):
        copia = df.copy()
        preparar_dados(df)
        pd.testing.assert_frame_equal(df, copia)

    def test_sem_valores_nulos(self, preparado):
        x_train, x_test, y_train, y_test, _ = preparado
        for parte in (x_train, x_test, y_train, y_test):
            assert not parte.isnull().values.any()

    def test_resultado_e_reproduzivel(self, df):
        a = preparar_dados(df)
        b = preparar_dados(df)
        pd.testing.assert_frame_equal(a[0], b[0])
        pd.testing.assert_frame_equal(a[1], b[1])


# ----------------------------------------------------------------------
# SMOTE: exige o pacote imbalanced-learn (esta em requirements.txt).
# Sem ele os testes abaixo sao pulados.
# ----------------------------------------------------------------------
@pytest.fixture
def smote_instalado():
    pytest.importorskip('imblearn')


def treino_com_fraudes(qtd_fraudes, n=100, seed=1):
    rng = np.random.default_rng(seed)
    x = pd.DataFrame(rng.normal(size=(n, 5)), columns=['a', 'b', 'c', 'd', 'e'])
    y = pd.Series(np.zeros(n, dtype=int))
    y.iloc[:qtd_fraudes] = 1
    x.iloc[:qtd_fraudes] += 3
    return x, y


class TestBalancearTreino:
    def test_deixa_as_classes_50_50(self, smote_instalado, preparado):
        x_train, _, y_train, _, _ = preparado
        _, y_res = balancear_treino(x_train, y_train)
        contagem = y_res.value_counts()
        assert contagem[0] == contagem[1]

    def test_classe_majoritaria_nao_muda(self, smote_instalado, preparado):
        x_train, _, y_train, _, _ = preparado
        _, y_res = balancear_treino(x_train, y_train)
        assert (y_res == 0).sum() == (y_train == 0).sum()

    def test_cresce_so_a_classe_minoritaria(self, smote_instalado, preparado):
        x_train, _, y_train, _, _ = preparado
        x_res, y_res = balancear_treino(x_train, y_train)
        assert len(x_res) == len(y_res)
        assert len(x_res) == 2 * (y_train == 0).sum()
        assert list(x_res.columns) == list(x_train.columns)

    def test_amostras_sinteticas_nao_tem_nulos(self, smote_instalado, preparado):
        x_train, _, y_train, _, _ = preparado
        x_res, _ = balancear_treino(x_train, y_train)
        assert not x_res.isnull().values.any()

    @pytest.mark.parametrize('qtd_fraudes', [2, 3, 10])
    def test_ajusta_vizinhos_quando_ha_poucas_fraudes(self, smote_instalado, qtd_fraudes):
        x, y = treino_com_fraudes(qtd_fraudes)
        _, y_res = balancear_treino(x, y)
        assert (y_res == 1).sum() == (y_res == 0).sum()

    def test_uma_unica_fraude_nao_e_suportada(self, smote_instalado):
        """SMOTE precisa de ao menos 2 amostras da classe minoritaria."""
        x, y = treino_com_fraudes(1)
        with pytest.raises(ValueError):
            balancear_treino(x, y)

    def test_pipeline_completo(self, smote_instalado, df):
        x_train, x_test, y_train, y_test, _ = preparar_dados(df)
        x_res, y_res = balancear_treino(x_train, y_train)
        assert len(x_test) == len(y_test) == int(len(df) * 0.20)  # teste fica intacto
        assert y_res.mean() == pytest.approx(0.5)
