/* Прогрессивный рендер хода диалога.
 *
 * Ядро htmx меняет содержимое один раз по завершении ответа, поэтому ход
 * отправляется через fetch: фрагменты HTML читаются из потока и добавляются
 * в ленту по мере исполнения тулов агентом.
 */

const FRAGMENT_SEPARATOR = "<!--fragment-->";

/* Отправка сообщения: лента пополняется по мере поступления фрагментов. */
function sendMessage(event) {
	event.preventDefault();

	var form = event.target;
	var input = form.querySelector('input[name="message"]');
	var text = input && input.value ? input.value.trim() : "";

	if (!text) {
		return;
	}

	var body = new FormData(form);

	appendUserMessage(text);
	appendThinking();
	scrollFeed();
	setTurnLocked(form, true);

	fetch(form.action, { method: "POST", body: body })
		.then(function(response) {
			// Истёкшая сессия: fetch следует редиректу на страницу входа
			if (response.redirected) {
				window.location.href = response.url;
				return;
			}

			return readTurnStream(response, function(successful) {
				finishTurn(form, input, successful);
			});
		})
		.catch(function() {
			appendErrorNote("Не удалось отправить сообщение; повторите попытку.");
			finishTurn(form, input, false);
		});
}

/* Подтверждение задачи: train готовится и ход конфигурации запускается
 * автоматически, без сообщения пользователя. */
function confirmTask(button) {
	button.disabled = true;

	var block = button.closest(".confirm-block");

	if (block) {
		block.remove();
	}

	appendThinking();
	scrollFeed();

	fetch(button.dataset.confirmUrl, { method: "POST" })
		.then(function(response) {
			if (response.redirected) {
				window.location.href = response.url;
				return;
			}

			return readTurnStream(response, function() {
				scrollFeed();
			});
		})
		.catch(function() {
			appendErrorNote("Не удалось подтвердить задачу; повторите попытку.");
			removeThinking();
			scrollFeed();
		});
}

/* Читает поток фрагментов; каждый завершается разделителем. */
async function readTurnStream(response, onFinished) {
	if (response.status === 204) {
		removeThinking();

		if (onFinished) {
			onFinished(true);
		}

		return;
	}

	if (!response.ok || !response.body) {
		appendErrorNote("Ошибка диалога (HTTP " + response.status + ").");
		removeThinking();

		if (onFinished) {
			onFinished(false);
		}

		return;
	}

	var reader = response.body.getReader();
	var decoder = new TextDecoder();
	var buffer = "";

	while (true) {
		var portion = await reader.read();

		if (portion.done) {
			break;
		}

		// stream: true - многобайтовые символы могут быть разрезаны пакетом
		buffer += decoder.decode(portion.value, { stream: true });
		buffer = consumeFragments(buffer);
	}

	buffer += decoder.decode();
	consumeFragments(buffer + FRAGMENT_SEPARATOR);

	removeThinking();

	if (onFinished) {
		onFinished(true);
	}

	scrollFeed();
}

/* Разделяет буфер по разделителю; остаток без разделителя возвращается. */
function consumeFragments(buffer) {
	var index = buffer.indexOf(FRAGMENT_SEPARATOR);

	while (index !== -1) {
		renderFragment(buffer.slice(0, index));
		buffer = buffer.slice(index + FRAGMENT_SEPARATOR.length);
		index = buffer.indexOf(FRAGMENT_SEPARATOR);
	}

	return buffer;
}

/* Вставляет фрагмент в DOM; OOB-фрагмент меню заменяет список диалогов. */
function renderFragment(fragment) {
	if (!fragment.trim()) {
		return;
	}

	if (fragment.indexOf('id="session-list"') !== -1) {
		replaceSessionMenu(fragment);
		return;
	}

	var feed = document.getElementById("messages");

	if (!feed) {
		return;
	}

	var node = parseFragment(fragment);

	if (!node) {
		return;
	}

	feed.appendChild(node);
	htmx.process(node); // hx-атрибуты (кнопка запуска обучения) работают и в потоке
	scrollFeed();
}

function replaceSessionMenu(fragment) {
	var menu = document.getElementById("session-list");

	if (!menu) {
		return;
	}

	var node = parseFragment(fragment);

	if (!node) {
		return;
	}

	node.removeAttribute("hx-swap-oob");
	menu.replaceWith(node);
	htmx.process(node);
}

/* Разбор фрагмента через template: без исполнения скриптов, с готовым узлом. */
function parseFragment(fragment) {
	var template = document.createElement("template");

	template.innerHTML = fragment;

	return template.content.firstElementChild;
}

function removeThinking() {
	document.querySelectorAll("#messages .thinking").forEach(function(element) {
		element.remove();
	});
}

function finishTurn(form, input, successful) {
	removeThinking();

	if (successful && input) {
		form.reset();
	}

	setTurnLocked(form, false);

	if (input) {
		input.focus();
	}

	scrollFeed();
}

function setTurnLocked(form, locked) {
	var input = form.querySelector('input[name="message"]');
	var button = form.querySelector("button");

	if (input) {
		input.disabled = locked;
	}

	if (button) {
		button.disabled = locked;
	}
}

function appendErrorNote(text) {
	var feed = document.getElementById("messages");

	if (!feed) {
		return;
	}

	var note = document.createElement("div");

	note.className = "chat-error";
	note.textContent = text; // вставка как текст, без HTML

	feed.appendChild(note);
	scrollFeed();
}

function appendUserMessage(text) {
	var feed = document.getElementById("messages");

	if (!feed) {
		return;
	}

	var article = document.createElement("article");

	article.className = "message message--user";

	var role = document.createElement("div");

	role.className = "message-role";
	role.textContent = "Вы";

	var body = document.createElement("div");

	body.className = "message-text";
	body.textContent = text; // вставка как текст, без HTML

	article.appendChild(role);
	article.appendChild(body);
	feed.appendChild(article);
}

function appendThinking() {
	var feed = document.getElementById("messages");

	if (!feed) {
		return;
	}

	var note = document.createElement("div");

	note.className = "tool-note thinking";
	note.innerHTML =
		'Думаю<span class="dots" aria-hidden="true">' +
		"<span>.</span><span>.</span><span>.</span>" +
		"</span>";

	feed.appendChild(note);
}

function scrollFeed() {
	var feed = document.getElementById("messages");

	if (feed) {
		feed.scrollTop = feed.scrollHeight;
	}
}
